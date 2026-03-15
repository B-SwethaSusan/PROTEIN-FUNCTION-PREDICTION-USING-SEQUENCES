"""
Database models for the Protein Function Prediction web application.
Uses SQLite via Flask-SQLAlchemy.
"""
import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    experiments = db.relationship("Experiment", backref="user", lazy="dynamic",
                                  order_by="Experiment.created_at.desc()")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f"<User {self.username}>"


class Experiment(db.Model):
    __tablename__ = "experiments"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    sequence = db.Column(db.Text, nullable=False)
    sequence_length = db.Column(db.Integer, nullable=False)
    threshold = db.Column(db.Float, default=0.5)
    status = db.Column(db.String(20), default="pending")  # pending, running, completed, failed
    error_message = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    completed_at = db.Column(db.DateTime, nullable=True)

    predictions = db.relationship("Prediction", backref="experiment", lazy="select",
                                   order_by="Prediction.probability.desc()")

    def to_dict(self):
        return {
            "id": self.id,
            "sequence": self.sequence[:50] + "..." if len(self.sequence) > 50 else self.sequence,
            "full_sequence": self.sequence,
            "sequence_length": self.sequence_length,
            "threshold": self.threshold,
            "status": self.status,
            "error_message": self.error_message,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "completed_at": self.completed_at.strftime("%Y-%m-%d %H:%M:%S") if self.completed_at else None,
            "top_predictions": [p.to_dict() for p in self.predictions[:3]],
        }


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    experiment_id = db.Column(db.Integer, db.ForeignKey("experiments.id"), nullable=False, index=True)
    go_id = db.Column(db.String(20), nullable=False)
    go_name = db.Column(db.String(200), default="")
    namespace = db.Column(db.String(5), default="")
    probability = db.Column(db.Float, nullable=False)
    rank = db.Column(db.Integer, nullable=False)

    def to_dict(self):
        return {
            "go_id": self.go_id,
            "go_name": self.go_name,
            "namespace": self.namespace,
            "probability": round(self.probability, 4),
            "rank": self.rank,
        }
