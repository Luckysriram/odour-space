"""One shared page layout for the printable PDF and high-resolution PNG."""
from io import BytesIO
from threading import Lock
from textwrap import wrap

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

_pdfium_lock = Lock()


def render_report(p, fmt):
    stream = BytesIO()
    c = Canvas(stream, pagesize=(600, 820))
    c.setTitle("Odour profile")
    ink, muted, blue = "#152b43", "#465f75", "#1463ab"

    def text(x, y, value, size=11, color=ink, bold=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.setFillColor(color)
        c.drawString(x, y, value)

    def rect(x, y, w, h, color):
        c.setFillColor(color)
        c.rect(x, y, w, h, stroke=0, fill=1)

    rect(0, 810, 600, 10, blue)
    text(36, 772, "ODOUR SPACE", 11, blue, True)
    text(36, 732, "Predicted odour profile", 27, ink, True)
    text(36, 706, "Model  " + p["model"], 10, muted)
    drawer = rdMolDraw2D.MolDraw2DCairo(600, 450)
    drawer.DrawMolecule(Chem.MolFromSmiles(p["smiles"]))
    drawer.FinishDrawing()
    c.drawImage(ImageReader(BytesIO(drawer.GetDrawingText())), 34, 529, 210, 157)
    text(270, 663, "Leading odour families", 13, ink, True)
    for i, f in enumerate(p["families"][:3]):
        text(270, 640 - 19*i, f["family"].capitalize())
        text(501, 640 - 19*i, f"{f['probability']:.0%}", 11, blue, True)
    if p["perception"]:
        q = p["perception"]
        text(270, 570, "Panel estimates (0-100)", 11, muted, True)
        text(270, 550, f"Intensity  {q['intensity']['value']:.0f}     Pleasantness  {q['pleasantness']['value']:.0f}")
        text(270, 534, "Intensity assumes a 1/1000 dilution.", 9, muted)
    c.setFont("Courier", 8)
    c.setFillColor(muted)
    for i, line in enumerate(wrap(p["smiles"], 108)):
        c.drawString(36, 507 - 10*i, line)
    text(36, 441, "Top 10 descriptors", 15, ink, True)
    for i, item in enumerate(p["labels"][:10]):
        y = 411 - 24*i
        text(36, y, item["label"].replace("_", " ").capitalize())
        rect(178, y, 320, 9, "#e9f0f6")
        rect(178, y, 320 * item["probability"], 9, blue)
        text(518, y, f"{item['probability']:.1%}", 10, ink, True)
    rect(36, 165, 528, 1, "#cbd9e6")
    if p["confidence"]:
        conf = p["confidence"]
        text(36, 139, f"Training similarity  {conf['max_train_similarity']:.2f}   /   {conf['level']}", 12, ink, True)
        for i, line in enumerate(wrap(conf["note"], 100)):
            text(36, 117 - 14*i, line, 10, muted)
    text(36, 53, "GoodScents and Leffingwell  /  OpenPOM curation  /  Stereochemistry ignored", 10, muted)
    text(36, 34, "Research estimates only. This report does not assess safety or regulatory status.", 10, muted)
    c.save()
    if fmt == "pdf":
        return stream.getvalue()
    import pypdfium2 as pdfium
    with _pdfium_lock, pdfium.PdfDocument(stream.getvalue()) as doc:
        page = doc[0]
        bitmap = page.render(scale=2)
        output = BytesIO()
        bitmap.to_pil().save(output, format="PNG")
        bitmap.close()
        page.close()
        return output.getvalue()
