"""Outbound SMTP email and generic chat-webhook delivery with durable outcomes."""
from __future__ import annotations
import smtplib, ssl, json
from email.message import EmailMessage
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from app.config import settings
from app.models.operations import NotificationLog

def _record(db, channel, recipient, subject, status, detail, ticket_id=None):
    db.add(NotificationLog(channel=channel,recipient=recipient or "",subject=subject or "",status=status,detail=detail[:2000],ticket_id=ticket_id))
    db.commit()

def send_email(db, to: str, subject: str, body: str, ticket_id=None) -> dict:
    if not settings.smtp_host or not settings.smtp_from_email:
        _record(db,"email",to,subject,"not_configured","Configure SMTP_HOST and SMTP_FROM_EMAIL",ticket_id)
        return {"sent":False,"status":"not_configured","detail":"SMTP is not configured"}
    try:
        if settings.smtp_username and not settings.smtp_password:
            raise ValueError("SMTP_PASSWORD is required when SMTP_USERNAME is configured")
        if settings.smtp_port != 465 and not settings.smtp_starttls:
            raise ValueError("SMTP_STARTTLS must be enabled for non-465 SMTP ports")
        message=EmailMessage(); message["From"]=settings.smtp_from_email; message["To"]=to; message["Subject"]=subject; message.set_content(body)
        if settings.smtp_port==465:
            with smtplib.SMTP_SSL(settings.smtp_host,settings.smtp_port,context=ssl.create_default_context(),timeout=15) as server:
                if settings.smtp_username: server.login(settings.smtp_username,settings.smtp_password)
                server.send_message(message)
        else:
            with smtplib.SMTP(settings.smtp_host,settings.smtp_port,timeout=15) as server:
                server.ehlo()
                if settings.smtp_starttls: server.starttls(context=ssl.create_default_context()); server.ehlo()
                if settings.smtp_username: server.login(settings.smtp_username,settings.smtp_password)
                server.send_message(message)
        _record(db,"email",to,subject,"sent","SMTP accepted message",ticket_id)
        return {"sent":True,"status":"sent","detail":"SMTP accepted message"}
    except (OSError,smtplib.SMTPException,ValueError) as exc:
        _record(db,"email",to,subject,"failed",str(exc),ticket_id)
        return {"sent":False,"status":"failed","detail":"SMTP delivery failed; inspect notification log"}

def send_chat_webhook(db, text: str, ticket_id=None) -> dict:
    if not settings.chat_webhook_url:
        _record(db,"chat_webhook","","ACSS ticket notification","not_configured","CHAT_WEBHOOK_URL is not configured",ticket_id)
        return {"sent":False,"status":"not_configured"}
    try:
        if not settings.chat_webhook_url.lower().startswith("https://"):
            raise ValueError("CHAT_WEBHOOK_URL must use HTTPS")
        body=json.dumps({"text":text}).encode()
        request=Request(settings.chat_webhook_url,data=body,headers={"Content-Type":"application/json"},method="POST")
        with urlopen(request,timeout=10) as response:
            if not 200 <= response.status < 300: raise OSError(f"Webhook returned HTTP {response.status}")
        _record(db,"chat_webhook","","ACSS ticket notification","sent","Webhook accepted message",ticket_id)
        return {"sent":True,"status":"sent"}
    except (OSError,URLError,HTTPError,ValueError) as exc:
        _record(db,"chat_webhook","","ACSS ticket notification","failed",str(exc),ticket_id)
        return {"sent":False,"status":"failed"}
