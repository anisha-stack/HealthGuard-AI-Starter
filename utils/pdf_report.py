from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import tempfile

def create_report(row):
    prediction_id, created_at, label, disease, prediction, probability = row
    path = Path(tempfile.gettempdir()) / f"healthguard-report-{prediction_id}.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle("HealthGuard AI - Educational Risk Report")
    c.setFont("Helvetica-Bold", 20)
    c.drawString(50, 790, "HealthGuard AI")
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 745, "Educational Prediction Summary")
    c.setFont("Helvetica", 11)
    lines = [
        f"Record: {prediction_id}",
        f"Date: {created_at}",
        f"Label: {label or 'Not provided'}",
        f"Model: {disease}",
        f"Output: {prediction}",
        f"Model score: {('Not available' if probability is None else f'{probability:.1%}')}",
        "",
        "IMPORTANT: This is an educational machine-learning output,",
        "not a medical diagnosis or treatment recommendation.",
        "Consult a qualified healthcare professional for medical advice."
    ]
    y = 710
    for line in lines:
        c.drawString(50, y, line)
        y -= 24
    c.save()
    return path
