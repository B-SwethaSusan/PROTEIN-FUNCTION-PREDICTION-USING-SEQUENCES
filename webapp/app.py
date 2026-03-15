"""
Flask web application for Protein Function Prediction.
Features: user auth, experiment tracking, real-time predictions via SocketIO.
"""
import datetime
import logging
import os
import secrets
import sys
import threading
from pathlib import Path

from flask import Flask, render_template, redirect, url_for, flash, request, jsonify
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_socketio import SocketIO, emit

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from webapp.models import db, User, Experiment, Prediction

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("webapp")

# ── App factory ──────────────────────────────────────────────────
def create_app():
    app = Flask(__name__,
                template_folder=str(Path(__file__).parent / "templates"),
                static_folder=str(Path(__file__).parent / "static"))

    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", secrets.token_hex(32))
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + str(
        Path(__file__).parent / "protein_pred.db"
    )
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    db.init_app(app)

    login_manager = LoginManager()
    login_manager.login_view = "login"
    login_manager.login_message = "Please log in to access the predictor."
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    socketio = SocketIO(app, async_mode="threading")

    # Store references on app for access in routes
    app.socketio = socketio
    app.predictor = None
    app.go_ontology = None

    with app.app_context():
        db.create_all()

    _load_model(app)
    _register_routes(app)
    _register_socket_events(app, socketio)

    return app, socketio


# ── Model loading ────────────────────────────────────────────────
def _load_model(app):
    """Load the trained model at startup."""
    import torch
    from config.settings import get_default_config
    from src.data_processing import LabelEncoder, GOOntology
    from src.model import build_model

    device = torch.device("cpu")

    # Find best checkpoint
    model_dir = PROJECT_ROOT / "models" / "protein_func_pred"
    ckpts = sorted(model_dir.glob("checkpoint_*.pt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        logger.warning("No checkpoints found — prediction will be unavailable.")
        return

    best_ckpt = ckpts[-1]
    logger.info(f"Loading checkpoint: {best_ckpt.name}")

    # Load label encoder
    enc_path = PROJECT_ROOT / "data" / "processed" / "default" / "label_encoder.pkl"
    if not enc_path.exists():
        logger.warning(f"Label encoder not found at {enc_path}")
        return

    encoder = LabelEncoder().load(enc_path)

    config = get_default_config()
    config.model.num_labels = encoder.num_labels
    config.model.backbone = "esm2_t6"
    config.model.freeze_backbone = True

    model = build_model(config)
    ckpt_data = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_data["model_state_dict"])
    model.to(device)
    model.eval()

    from src.dataset import get_tokenizer
    from src.inference import Predictor
    tokenizer, is_t5 = get_tokenizer(config)

    predictor = Predictor(model, tokenizer, encoder, config, device, is_t5)
    app.predictor = predictor

    # Load GO ontology for term names
    obo_path = PROJECT_ROOT / "data" / "raw" / "go.obo"
    if obo_path.exists():
        try:
            app.go_ontology = GOOntology(obo_path)
            logger.info(f"GO ontology loaded: {len(app.go_ontology.id_to_name):,} terms")
        except Exception as e:
            logger.warning(f"Could not load GO ontology: {e}")

    logger.info(f"Model loaded: {encoder.num_labels} labels, backbone=esm2_t6")


# ── Routes ───────────────────────────────────────────────────────
def _register_routes(app):

    @app.route("/")
    def index():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")

            if not username or not password:
                flash("Please enter both username and password.", "error")
                return render_template("login.html")

            user = User.query.filter_by(username=username).first()
            if user is None or not user.check_password(password):
                flash("Invalid username or password.", "error")
                return render_template("login.html")

            login_user(user)
            next_page = request.args.get("next")
            return redirect(next_page or url_for("dashboard"))

        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")

            errors = []
            if not username or len(username) < 3:
                errors.append("Username must be at least 3 characters.")
            if not email or "@" not in email:
                errors.append("Please enter a valid email address.")
            if len(password) < 6:
                errors.append("Password must be at least 6 characters.")
            if password != confirm:
                errors.append("Passwords do not match.")

            if User.query.filter_by(username=username).first():
                errors.append("Username already taken.")
            if User.query.filter_by(email=email).first():
                errors.append("Email already registered.")

            if errors:
                for e in errors:
                    flash(e, "error")
                return render_template("register.html")

            user = User(username=username, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()

            flash("Account created! Please log in.", "success")
            return redirect(url_for("login"))

        return render_template("register.html")

    @app.route("/logout")
    @login_required
    def logout():
        logout_user()
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        experiments = current_user.experiments.limit(50).all()
        model_loaded = app.predictor is not None
        return render_template("dashboard.html",
                               experiments=experiments,
                               model_loaded=model_loaded)

    @app.route("/api/experiments")
    @login_required
    def api_experiments():
        experiments = current_user.experiments.limit(50).all()
        return jsonify([e.to_dict() for e in experiments])

    @app.route("/api/experiments/<int:exp_id>/download")
    @login_required
    def download_experiment(exp_id):
        """Download all predictions for an experiment as CSV."""
        exp = db.session.get(Experiment, exp_id)
        if exp is None or exp.user_id != current_user.id:
            return jsonify({"error": "Not found"}), 404
        import csv
        import io
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Rank", "GO_ID", "GO_Name", "Namespace", "Probability"])
        for pred in exp.predictions:
            writer.writerow([pred.rank, pred.go_id, pred.go_name,
                             pred.namespace, round(pred.probability, 4)])
        response = app.response_class(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition":
                     f"attachment; filename=experiment_{exp_id}_predictions.csv"}
        )
        return response


# ── SocketIO events ─────────────────────────────────────────────
def _register_socket_events(app, socketio):

    @socketio.on("run_prediction")
    def handle_prediction(data):
        if not current_user.is_authenticated:
            emit("prediction_error", {"error": "Not authenticated."})
            return

        sequence = data.get("sequence", "").strip()
        threshold = float(data.get("threshold", 0.5))

        # Validate input
        from src.validation import validate_sequence, SequenceValidationError
        try:
            cleaned, warnings = validate_sequence(sequence)
        except SequenceValidationError as e:
            emit("prediction_error", {"error": str(e)})
            return

        if app.predictor is None:
            emit("prediction_error", {"error": "Model not loaded. Please contact administrator."})
            return

        # Create experiment record
        experiment = Experiment(
            user_id=current_user.id,
            sequence=cleaned,
            sequence_length=len(cleaned),
            threshold=threshold,
            status="running",
        )
        db.session.add(experiment)
        db.session.commit()
        exp_id = experiment.id

        # Emit "running" status immediately
        emit("prediction_status", {
            "experiment_id": exp_id,
            "status": "running",
            "message": f"Processing sequence ({len(cleaned)} residues)...",
        })

        # Send warnings
        for w in warnings:
            emit("prediction_warning", {"experiment_id": exp_id, "warning": w})

        # Capture session ID before spawning thread (request context won't be available)
        sid = request.sid

        # Run prediction in background thread
        def run_in_background():
            with app.app_context():
                try:
                    result = app.predictor.predict(
                        cleaned, threshold=threshold, top_k=50
                    )

                    exp = db.session.get(Experiment, exp_id)
                    exp.status = "completed"
                    exp.completed_at = datetime.datetime.utcnow()

                    # Filter out shallow/root GO terms (depth < 3) for
                    # more specific, informative predictions
                    raw_items = result.get("top_k", [])
                    if app.go_ontology:
                        informative = [
                            (go_id, prob) for go_id, prob in raw_items
                            if app.go_ontology.is_informative(go_id, min_depth=3)
                        ]
                    else:
                        informative = raw_items

                    # Save top 20 informative predictions to DB
                    ns_map = {
                        "molecular_function": "MF",
                        "biological_process": "BP",
                        "cellular_component": "CC",
                    }
                    for rank, (go_id, prob) in enumerate(informative[:20], 1):
                        go_name = ""
                        namespace = ""
                        if app.go_ontology:
                            go_name = app.go_ontology.id_to_name.get(go_id, "")
                            ns_raw = app.go_ontology.id_to_namespace.get(go_id, "")
                            namespace = ns_map.get(ns_raw, ns_raw)

                        pred = Prediction(
                            experiment_id=exp_id,
                            go_id=go_id,
                            go_name=go_name,
                            namespace=namespace,
                            probability=float(prob),
                            rank=rank,
                        )
                        db.session.add(pred)

                    db.session.commit()

                    # Emit top 5 informative predictions for live result
                    top5 = [
                        {
                            "go_id": go_id,
                            "go_name": app.go_ontology.id_to_name.get(go_id, "") if app.go_ontology else "",
                            "probability": round(float(prob), 4),
                            "rank": i + 1,
                        }
                        for i, (go_id, prob) in enumerate(informative[:5])
                    ]

                    socketio.emit("prediction_complete", {
                        "experiment_id": exp_id,
                        "status": "completed",
                        "sequence_length": result["sequence_length"],
                        "num_predicted": result["num_predicted"],
                        "top_predictions": top5,
                        "experiment": exp.to_dict(),
                    }, room=sid)

                except Exception as e:
                    logger.exception(f"Prediction failed for experiment {exp_id}")
                    exp = db.session.get(Experiment, exp_id)
                    exp.status = "failed"
                    exp.error_message = str(e)[:500]
                    db.session.commit()

                    socketio.emit("prediction_error", {
                        "experiment_id": exp_id,
                        "error": f"Prediction failed: {str(e)[:200]}",
                    }, room=sid)

        thread = threading.Thread(target=run_in_background, daemon=True)
        thread.start()


# ── Entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    app, socketio = create_app()
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"Starting server on http://localhost:{port}")
    socketio.run(app, host="0.0.0.0", port=port, debug=False, allow_unsafe_werkzeug=True)
