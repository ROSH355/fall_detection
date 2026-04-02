# ============================================================
#  Phase 10 — Alert System
#  Console + log file + optional email
# ============================================================
import time
import smtplib
import os
from email.mime.text import MIMEText
from datetime import datetime

from config import (LOG_PATH, ALERT_COOLDOWN_SEC,
                    EMAIL_ENABLED, EMAIL_SENDER,
                    EMAIL_PASSWORD, EMAIL_RECEIVER)


class AlertSystem:

    def __init__(self):
        self.last_alert_time = 0
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    def _cooldown_ok(self) -> bool:
        return (time.time() - self.last_alert_time) > ALERT_COOLDOWN_SEC

    def _log(self, message: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(f"\n{'='*55}")
        print(f"  ALERT: {line}")
        print(f"{'='*55}\n")
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # def _send_email(self, subject: str, body: str):

    #     if not EMAIL_ENABLED:
    #         print("Email disabled.")
    #         return

    #     try:
    #         print("Connecting to Gmail SMTP...")

    #         server = smtplib.SMTP("smtp.gmail.com", 587)
    #         server.ehlo()
    #         server.starttls()
    #         server.ehlo()

    #         print("Logging in...")
    #         server.login(EMAIL_SENDER, EMAIL_PASSWORD)

    #         msg = MIMEText(body)
    #         msg["Subject"] = subject
    #         msg["From"] = EMAIL_SENDER
    #         msg["To"] = EMAIL_RECEIVER

    #         server.sendmail(
    #             EMAIL_SENDER,
    #             EMAIL_RECEIVER,
    #             msg.as_string()
    #         )

    #         server.quit()
    #         print("✅ Email sent successfully!")

    #     except Exception as e:
    #         print(f"❌ Email send failed: {e}")

    def _send_email(self, subject: str, body: str):

        if not EMAIL_ENABLED:
            print("Email disabled.")
            return

        try:
            print("Connecting via Gmail SSL...")

            server = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10)

            print("Logging in...")
            server.login(EMAIL_SENDER, EMAIL_PASSWORD)

            msg = MIMEText(body)
            msg["Subject"] = subject
            msg["From"] = EMAIL_SENDER
            msg["To"] = EMAIL_RECEIVER

            server.sendmail(
                EMAIL_SENDER,
                EMAIL_RECEIVER,
                msg.as_string()
            )

            server.quit()
            print("✅ EMAIL SENT SUCCESSFULLY")

        except Exception as e:
            print("❌ EMAIL ERROR:", e)

    # ── Public API ────────────────────────────────────────────
    def send_fall_alert(self):
        if not self._cooldown_ok():
            return
        self.last_alert_time = time.time()
        msg = "FALL DETECTED — elderly person may need help!"
        self._log(msg)
        self._send_email("FALL ALERT", msg)

    def send_inactivity_alert(self, seconds: float):
        if not self._cooldown_ok():
            return
        self.last_alert_time = time.time()
        msg = (f"INACTIVITY ALERT — no movement for "
               f"{seconds:.0f}s after fall!")
        self._log(msg)
        self._send_email("INACTIVITY ALERT", msg)
