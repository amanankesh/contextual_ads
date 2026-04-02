import json
import base64
import smtplib
import requests
import jwt  # pip install pyjwt
from email.message import EmailMessage
from pathlib import Path


class OAuth2SMTPMailer:
    def __init__(self, client_id, client_secret, tenant_id, username, token_file="tokens.json"):
        self.client_id = client_id
        self.client_secret = client_secret
        self.tenant_id = tenant_id
        self.username = username
        self.token_url = f"https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"
        self.token_file = Path(token_file)
        self.tokens = self.load_tokens()

    def load_tokens(self):
        if not self.token_file.exists():
            raise FileNotFoundError("Token file not found. Run initial OAuth2 code grant flow first.")
        with open(self.token_file, "r") as f:
            return json.load(f)

    def save_tokens(self):
        with open(self.token_file, "w") as f:
            json.dump(self.tokens, f)

    def refresh_access_token(self):
        # print("[🔄] Refreshing access token...")
        data = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "grant_type": "refresh_token",
            "refresh_token": self.tokens["refresh_token"],
            "scope": "offline_access https://outlook.office365.com/SMTP.Send"
        }
        response = requests.post(self.token_url, data=data)
        response.raise_for_status()
        self.tokens = response.json()
        self.save_tokens()
        # print("[✅] Token refreshed and saved.")
        self.print_token_scope()

    def print_token_scope(self):
        access_token = self.tokens["access_token"]
        # print("\n[🔍] Decoding access token...")
        try:
            header = jwt.get_unverified_header(access_token)
            claims = jwt.decode(access_token, options={"verify_signature": False})
            scopes = claims.get("scp", "(no scope found)")
            # print(f"[📜] Token scopes: {scopes}")
            if "SMTP.Send" not in scopes:
                print("⚠️  Token is missing 'SMTP.Send' scope! Email will likely fail.")
        except Exception as e:
            print(f"[❌] Failed to decode token: {e}")

    def send_email(self, subject, body, to_addrs=[], cc_addrs=[], bcc_addrs=[], attachments=None):
        self.refresh_access_token()
        access_token = self.tokens["access_token"]

        # Create message
        msg = EmailMessage()
        msg['Subject'] = subject
        msg['From'] = self.username
        if to_addrs:
            msg['To'] = ", ".join(to_addrs)
        if cc_addrs:
            msg['Cc'] = ", ".join(cc_addrs)
        if bcc_addrs:
            msg['Bcc'] = ", ".join(bcc_addrs)
        msg.set_content(body)

        # Attach files
        if attachments:
            for path in attachments:
                file_path = Path(path)
                with open(file_path, "rb") as f:
                    msg.add_attachment(
                        f.read(),
                        maintype="application",
                        subtype="octet-stream",
                        filename=file_path.name
                    )

        # Generate XOAUTH2 string
        auth_string = f"user={self.username}\1auth=Bearer {access_token}\1\1"
        auth_string = base64.b64encode(auth_string.encode()).decode()

        # print("\n[📤] Connecting to Office365 SMTP...")
        try:
            with smtplib.SMTP("smtp.office365.com", 587) as server:
                # server.set_debuglevel(1)  # Show SMTP exchange
                server.ehlo()
                server.starttls()
                server.ehlo()
                code, response = server.docmd("AUTH", "XOAUTH2 " + auth_string)
                if code != 235:
                    raise smtplib.SMTPAuthenticationError(code, response)
                server.send_message(msg)
            # print("[✅] Email sent successfully.")
        except smtplib.SMTPAuthenticationError as e:
            print(f"[❌] SMTP auth failed: {e.smtp_code} - {e.smtp_error.decode()}")
            print("👉 Likely causes: bad token, missing scope, mailbox disabled, or tenant policy.")
        except Exception as e:
            print(f"[❌] SMTP error: {e}")
