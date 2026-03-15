"""Test the web application: register, login, and verify dashboard."""
import urllib.request
import urllib.parse
import http.cookiejar
import json

BASE = "http://127.0.0.1:5000"

# Use cookie jar for session persistence
cj = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

def post(url, data):
    encoded = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(url, data=encoded, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        resp = opener.open(req)
        return resp.status, resp.url, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.url, e.read().decode()

def get(url):
    resp = opener.open(url)
    return resp.status, resp.url, resp.read().decode()

print("=" * 60)
print("WEB APP INTEGRATION TEST")
print("=" * 60)

# 1) Register a test user
print("\n1. Register user 'testuser'...")
status, url, body = post(f"{BASE}/register", {
    "username": "testuser",
    "email": "test@example.com",
    "password": "test123",
    "confirm_password": "test123",
})
print(f"   Status: {status}, Redirected to: {url}")
print(f"   Success: {'Account created' in body or 'Sign In' in body}")

# 2) Login
print("\n2. Login as 'testuser'...")
status, url, body = post(f"{BASE}/login", {
    "username": "testuser",
    "password": "test123",
})
print(f"   Status: {status}, Redirected to: {url}")
print(f"   Dashboard loaded: {'Predict Protein Function' in body}")
print(f"   Username shown: {'testuser' in body}")
print(f"   Model loaded: {'Model not loaded' not in body}")

# 3) Check experiments API
print("\n3. Check experiments API...")
status, url, body = get(f"{BASE}/api/experiments")
print(f"   Status: {status}")
experiments = json.loads(body)
print(f"   Experiments: {len(experiments)}")

# 4) Invalid login attempt
print("\n4. Test invalid login...")
status, url, body = post(f"{BASE}/login", {
    "username": "wronguser",
    "password": "wrongpass",
})
print(f"   Status: {status}")
print(f"   Error shown: {'Invalid username or password' in body}")

# 5) Duplicate registration
print("\n5. Test duplicate registration...")
status, url, body = post(f"{BASE}/register", {
    "username": "testuser",
    "email": "test@example.com",
    "password": "test123",
    "confirm_password": "test123",
})
print(f"   Status: {status}")
print(f"   Error shown: {'already' in body}")

# 6) Password mismatch
print("\n6. Test password mismatch...")
status, url, body = post(f"{BASE}/register", {
    "username": "testuser2",
    "email": "test2@example.com",
    "password": "test123",
    "confirm_password": "test456",
})
print(f"   Status: {status}")
print(f"   Error shown: {'do not match' in body}")

print("\n" + "=" * 60)
print("ALL TESTS COMPLETE")
print("=" * 60)
