"""Rapport PDF du portefeuille virtuel. Aucun ordre réel, données enregistrées uniquement."""
from datetime import datetime, timezone
from io import BytesIO

from .portfolio_storage import safe_number


def money(value, decimals=2, signed=False):
    number = safe_number(value)
    if number is None:
        return "Indisponible"
    return f"{number:+,.{decimals}f} USD" if signed else f"{number:,.{decimals}f} USD"


def create_portfolio_pdf(mode, wallet, snapshots, market_price=None, market_date=None):
    """Retourne un PDF contenant la valorisation, la courbe et les transactions."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                   TableStyle, LongTable, Image)
    from xml.sax.saxutils import escape
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import matplotlib.dates as mdates

    ink = colors.HexColor("#14233A")
    navy = colors.HexColor("#153B65")
    muted = colors.HexColor("#526478")
    line = colors.HexColor("#D9E2EC")
    pale = colors.HexColor("#F2F6FA")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ReportTitle", fontName="Helvetica-Bold", fontSize=23,
                              leading=28, textColor=ink, spaceAfter=6))
    styles.add(ParagraphStyle("ReportLead", fontName="Helvetica", fontSize=10,
                              leading=14, textColor=muted, spaceAfter=12))
    styles.add(ParagraphStyle("Section", fontName="Helvetica-Bold", fontSize=13,
                              leading=18, textColor=navy, spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle("Small", fontName="Helvetica", fontSize=8.2,
                              leading=11, textColor=muted))
    styles.add(ParagraphStyle("Cell", fontName="Helvetica", fontSize=8.5,
                              leading=11, textColor=ink))
    styles.add(ParagraphStyle("TableHead", fontName="Helvetica-Bold", fontSize=8.3,
                              leading=10.5, textColor=colors.white))
    mode_label = "Débutant" if mode == "beginner" else "Avancé"
    price = safe_number(market_price)
    if price is None or price <= 0 or market_date is None:
        price = None
    shares = float(wallet["shares"])
    cash = float(wallet["cash"])
    basis = float(wallet["cost_basis"])
    value = shares * price if price is not None else (0.0 if shares == 0 else None)
    total = cash + value if value is not None else None
    latent = value-basis if value is not None and shares > 0 and basis > 0 else (0.0 if shares == 0 else None)
    average = basis/shares if shares > 0 and basis > 0 else None
    realized = wallet["realized_pnl"]
    all_pnl = total-wallet["deposits"] if total is not None else None
    now = datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M UTC")
    doc_buffer = BytesIO()
    doc = SimpleDocTemplate(doc_buffer, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm,
                            topMargin=22*mm, bottomMargin=20*mm,
                            title=f"XLE - Rapport portefeuille {mode_label}", author="XLE Trading Assistant")
    content_width = 174*mm
    story = [Paragraph("Rapport du portefeuille XLE", styles["ReportTitle"]),
             Paragraph(f"Mode {mode_label} | Simulation virtuelle | Généré le {now}", styles["ReportLead"])]

    def p(txt, style="Cell"):
        return Paragraph(escape(str(txt)).replace("\n", "<br/>"), styles[style])

    def make_table(columns, rows, widths):
        data = [[p(x, "TableHead") for x in columns]]+[[p(x) for x in r] for r in rows]
        result = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        result.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),navy), ("VALIGN",(0,0),(-1,-1),"TOP"),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,pale]),
            ("LINEBELOW",(0,0),(-1,0),0.4,navy),
            ("LINEBELOW",(0,1),(-1,-1),0.35,line),
            ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
            ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
        ]))
        return result

    story.append(Paragraph("Situation actuelle", styles["Section"]))
    rows=[
        ("Capital versé", money(wallet["deposits"]), "Cash disponible", money(cash)),
        ("Valeur totale", money(total), "Gain/perte net total", money(all_pnl, signed=True)),
        ("Parts XLE", f"{shares:.6f}", "Valeur des parts", money(value)),
        ("Prix d'achat moyen (frais inclus)", money(average), "Dernier cours XLE", money(price)),
        ("Coût des parts détenues", money(basis), "Gain/perte latent(e)", money(latent, signed=True)),
        ("Gains/pertes réalisés", money(realized, signed=True), "Séance de cotation",
         str(market_date)[:10] if price is not None else "Indisponible"),
    ]
    story.append(make_table(["Indicateur","Valeur","Indicateur","Valeur"],rows,[48*mm,39*mm,48*mm,39*mm]))
    story.append(Spacer(1,6*mm))
    story.append(p("Les valeurs sont simulées et le cours peut être différé. Les gains latents ne sont pas encaissés ; les frais de vente futurs ne sont pas déduits.", "Small"))
    if wallet.get("legacy_estimate"):
        story.append(p("Le prix de revient antérieur à la mise à jour a été reconstitué à titre estimatif.", "Small"))
    story.append(Paragraph("Evolution de la valeur du portefeuille", styles["Section"]))
    if snapshots:
        dates = [datetime.fromisoformat(r["recorded_at"].replace("Z","+00:00")) for r in snapshots]
        fig = Figure(figsize=(7.0,2.85),dpi=130,facecolor="white")
        FigureCanvasAgg(fig)
        ax=fig.add_subplot(111)
        ax.plot(dates,[r["total_value"] for r in snapshots],color="#0D7490",linewidth=2,
                marker="o" if len(dates)<8 else None,label="Valeur du portefeuille")
        ax.plot(dates,[r["deposits"] for r in snapshots],color="#8393A6",linestyle="--",
                linewidth=1.6,marker="." if len(dates)<8 else None,label="Capital versé")
        ax.set_ylabel("USD",fontsize=9)
        loc=mdates.AutoDateLocator(minticks=2,maxticks=5)
        ax.xaxis.set_major_locator(loc)
        if (dates[-1]-dates[0]).total_seconds() < 60:
            # Plusieurs opérations peuvent avoir lieu dans la même seconde.
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
            if len(dates) <= 6:
                ax.set_xticks(dates)
                ax.set_xticklabels([d.strftime("%H:%M:%S.%f")[:12] for d in dates],
                                   rotation=15, ha="right")
            ax.set_xlabel(dates[0].strftime("%d/%m/%Y – UTC"), fontsize=8)
        else:
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            ax.set_xlabel("Date d'enregistrement (UTC)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.22)
        ax.legend(loc="best",fontsize=8,frameon=False)
        fig.tight_layout(pad=1.1)
        buf=BytesIO()
        fig.savefig(buf,format="png",dpi=150)
        buf.seek(0)
        story.append(Image(buf,width=content_width,height=71*mm))
        story.append(p("Points réellement enregistrés par l'application. Une valorisation sans cours disponible est omise.", "Small"))
    else:
        story.append(p("Aucun historique de valorisation disponible."))
    story.append(Paragraph("Journal des transactions", styles["Section"]))
    history=wallet.get("history",[])
    if history:
        transactions=[]
        for event in history:
            dt=str(event.get("Date",""))[:16].replace("T"," ")
            action=event.get("Opération",event.get("Action",""))
            q=safe_number(event.get("Quantité XLE"))
            amt=event.get("Montant ($)",event.get("Montant opération ($)",event.get("Montant Investi ($)")))
            transactions.append([
                dt,action,money(amt),f"{q:.6f}" if q is not None else "-",
                money(event.get("Prix XLE ($)")),money(event.get("Frais ($)")),
                money(event.get("P&L réalisé ($)"),signed=True),
            ])
        story.append(make_table(["Date","Opération","Montant","Parts","Cours","Frais","P&L réalisé"],
                                transactions,[29*mm,26*mm,27*mm,24*mm,25*mm,20*mm,23*mm]))
    else:
        story.append(p("Aucune transaction enregistrée."))
    def on_page(canvas, document):
        w,h=A4
        canvas.setStrokeColor(line)
        canvas.line(18*mm,h-16*mm,w-18*mm,h-16*mm)
        canvas.setFont("Helvetica-Bold",9)
        canvas.setFillColor(navy)
        canvas.drawString(18*mm,h-12*mm,"XLE TRADING ASSISTANT")
        canvas.setFont("Helvetica",8)
        canvas.setFillColor(muted)
        canvas.drawRightString(w-18*mm,h-12*mm,"PORTEFEUILLE VIRTUEL")
        canvas.line(18*mm,15*mm,w-18*mm,15*mm)
        canvas.drawString(18*mm,10*mm,"Simulation pédagogique - aucune opération réelle")
        canvas.drawRightString(w-18*mm,10*mm,f"Page {document.page}")
    doc.build(story,onFirstPage=on_page,onLaterPages=on_page)
    return doc_buffer.getvalue()
