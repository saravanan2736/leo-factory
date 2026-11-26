"""One-time helper: log in to YouTube and print the refresh token for GitHub Secrets.

Usage (on any computer, once):
    python tools/get_youtube_token.py YOUR_CLIENT_ID YOUR_CLIENT_SECRET
A browser opens → choose the channel's Google account → allow → token is printed.
"""
import http.server
import sys
import urllib.parse
import webbrowser

import requests

PORT = 8765
REDIRECT = f"http://127.0.0.1:{PORT}"
SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    client_id, client_secret = sys.argv[1], sys.argv[2]
    url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
        "client_id": client_id, "redirect_uri": REDIRECT, "response_type": "code",
        "scope": SCOPES, "access_type": "offline", "prompt": "consent"})
    code_box = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            code_box["code"] = q.get("code", [""])[0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Done. You can close this tab and go back to the terminal.")

        def log_message(self, *a):
            pass

    print("Opening browser for Google login...\nIf it doesn't open, visit:\n" + url)
    webbrowser.open(url)
    http.server.HTTPServer(("127.0.0.1", PORT), Handler).handle_request()
    if not code_box.get("code"):
        sys.exit("No authorization code received.")
    r = requests.post("https://oauth2.googleapis.com/token", data={
        "code": code_box["code"], "client_id": client_id, "client_secret": client_secret,
        "redirect_uri": REDIRECT, "grant_type": "authorization_code"}, timeout=30)
    r.raise_for_status()
    token = r.json().get("refresh_token")
    if not token:
        sys.exit("Google did not return a refresh token. Remove the app's access at "
                 "myaccount.google.com/permissions and run this again.")
    print("\nYT_REFRESH_TOKEN (add to GitHub Secrets, keep it private):\n")
    print(token)


if __name__ == "__main__":
    main()
