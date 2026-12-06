"""Teknik raporu depodaki CSV dosyalarından ve outputs/ görsellerinden üretip outputs/ klasörüne yazar."""

from csv import DictReader
from html import escape
from math import atan2, cos, pi, sin
from pathlib import Path
import os

from PIL import Image as Raster
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak, Flowable, HRFlowable, Image, KeepTogether, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PDF = OUT / "Goruntu_Isleme_Teknik_Rapor_Emircan_Demir.pdf"
REPO = "https://github.com/EmircanDemirTR/gowt1-hucre-sayimi"
REPO_LABEL = REPO.removeprefix("https://")
TITLE = "Mikroskobik görüntülerde hücre segmentasyonu, sayımı ve zamansal analiz"
WIDTH, HEIGHT = A4
SIDE_MARGIN = 64
CONTENT_WIDTH = WIDTH - 2 * SIDE_MARGIN
INK = colors.HexColor("#1b1b1b")
THIN_RULE = colors.HexColor("#a0a0a0")
LINK_COLOR = "#1f4e79"
MINUS = "−"

def register_fonts():
    """Windows'ta Cambria'yı, başka sistemlerde Matplotlib ile gelen DejaVu Serif'i kaydeder."""
    windows_fonts = Path(os.environ.get("WINDIR", "")) / "Fonts"
    if (windows_fonts / "cambria.ttc").exists():
        faces = {"Serif": ("cambria.ttc", 0), "SerifBold": ("cambriab.ttf", None),
                 "SerifItalic": ("cambriai.ttf", None), "SerifBoldItalic": ("cambriaz.ttf", None)}
        font_dir = windows_fonts
    else:
        import matplotlib
        font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        faces = {"Serif": ("DejaVuSerif.ttf", None), "SerifBold": ("DejaVuSerif-Bold.ttf", None),
                 "SerifItalic": ("DejaVuSerif-Italic.ttf", None),
                 "SerifBoldItalic": ("DejaVuSerif-BoldItalic.ttf", None)}
    for name, (filename, index) in faces.items():
        options = {} if index is None else {"subfontIndex": index}
        pdfmetrics.registerFont(TTFont(name, str(font_dir / filename), **options))
    pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="SerifBold", italic="SerifItalic",
                                   boldItalic="SerifBoldItalic")


register_fonts()


def style(name, size, leading, font="Serif", **options):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading, textColor=INK, **options)


STYLES = {
    "title": style("title", 17, 21, "SerifBold", spaceAfter=8),
    "meta": style("meta", 10.5, 14),
    "section": style("section", 12.5, 16, "SerifBold", spaceBefore=13, spaceAfter=5, keepWithNext=True),
    "sub": style("sub", 10.5, 14, "SerifBold", spaceBefore=7, spaceAfter=2, keepWithNext=True),
    "body": style("body", 10.5, 14.6, alignment=TA_JUSTIFY, spaceAfter=6, allowWidows=0, allowOrphans=0),
    "caption": style("caption", 9.5, 12.4, alignment=TA_JUSTIFY, spaceBefore=4, spaceAfter=10),
    "table_title": style("table_title", 9.5, 12.4, spaceBefore=4, spaceAfter=4, keepWithNext=True),
    "note": style("note", 8.8, 11.6, alignment=TA_JUSTIFY, spaceAfter=9),
    "reference": style("reference", 9.8, 13, leftIndent=20, firstLineIndent=-20, spaceAfter=4),
}

story = []


def p(text, style_name="body"):
    story.append(Paragraph(text, STYLES[style_name]))


def section(text):
    story.append(CondPageBreak(90))
    p(text, "section")


def sub(text):
    p(text, "sub")


def figure(number, filename, caption, width=CONTENT_WIDTH, max_height=520, heading=None):
    path = OUT / filename
    if not path.exists():
        raise SystemExit(f"{path} bulunamadı. Önce dört notebook'u ve rapor/rapor_sekilleri.py betiğini çalıştırın.")
    with Raster.open(path) as image:
        px_width, px_height = image.size
    scale = min(width / px_width, max_height / px_height)
    block = [Paragraph(heading, STYLES["sub"])] if heading else []
    story.append(KeepTogether([
        *block,
        Image(path, width=px_width * scale, height=px_height * scale, hAlign="CENTER"),
        Paragraph(f"<b>Şekil {number}.</b> {caption}", STYLES["caption"]),
    ]))


def table(number, title, headers, data, widths, left=(0,), bold_rows=(), rules_after=(), size=9.2,
          foot=None):
    """Üstte, başlık altında ve en altta çizgi olan, dolgusuz bir tablo ekler."""
    p(f"<b>Tablo {number}.</b> {title}", "table_title")
    cells = []
    for index, row in enumerate([headers, *data]):
        bold = index == 0 or index - 1 in bold_rows
        cells.append([
            Paragraph(escape(str(value)), style(
                "cell", size, size + 2.6, "SerifBold" if bold else "Serif",
                alignment=TA_LEFT if col in left else TA_CENTER,
            ))
            for col, value in enumerate(row)
        ])
    grid = Table(cells, colWidths=[CONTENT_WIDTH * w for w in widths], repeatRows=1, hAlign="LEFT")
    commands = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    commands += [("LINEBELOW", (0, row + 1), (-1, row + 1), 0.3, THIN_RULE) for row in rules_after]
    grid.setStyle(TableStyle(commands))
    story.append(grid)
    story.append(Spacer(1, 4 if foot else 10))
    if foot:
        p(foot, "note")


def csv(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as file:
        return list(DictReader(file))


def dec(value, places=2, sign=False):
    text = f"{float(value):{'+' if sign else ''}.{places}f}".replace(".", ",")
    return text.replace("-", MINUS)


def link(url, label=None):
    return f'<link href="{escape(url)}" color="{LINK_COLOR}">{escape(label or url)}</link>'


def arrow(canvas, x1, y1, x2, y2, head=4.5):
    canvas.line(x1, y1, x2, y2)
    angle = atan2(y2 - y1, x2 - x1)
    for side in (-1, 1):
        wing = angle + pi + side * 0.45
        canvas.line(x2, y2, x2 + head * cos(wing), y2 + head * sin(wing))


class PipelineDiagram(Flowable):
    """Nihai pipeline'ın altı adımını iki satırlık bir akış olarak çizer."""

    stages = (
        ("Ham TIFF", "tek kanal, 8 bit"),
        ("CLAHE", "clip limit 2,0, 8×8 karo"),
        ("Gaussian filtre", "5×5, sigma otomatik"),
        ("Adaptif Gaussian eşik", f"151×151, C = {MINUS}8"),
        ("Closing", "5×5 elips, bir uygulama"),
        ("Bileşen sayımı", "8 komşuluk, alan ≥ 50 px²"),
    )

    def __init__(self):
        super().__init__()
        self.width = CONTENT_WIDTH
        self.height = 122

    def draw(self):
        canvas = self.canv
        gap, box_height = 26, 44
        box_width = (self.width - 2 * gap) / 3
        top, bottom = 74, 4
        columns = (0, box_width + gap, 2 * (box_width + gap))
        slots = [(columns[0], top), (columns[1], top), (columns[2], top),
                 (columns[2], bottom), (columns[1], bottom), (columns[0], bottom)]
        canvas.setStrokeColor(INK)
        canvas.setFillColor(INK)
        canvas.setLineWidth(0.6)
        for index, ((x, y), (name, setting)) in enumerate(zip(slots, self.stages), 1):
            canvas.rect(x, y, box_width, box_height, stroke=1, fill=0)
            canvas.setFont("SerifBold", 9.6)
            canvas.drawCentredString(x + box_width / 2, y + 26, f"{index}. {name}")
            canvas.setFont("Serif", 8.8)
            canvas.drawCentredString(x + box_width / 2, y + 11, setting)
        for (x1, y1), (x2, y2) in zip(slots, slots[1:]):
            middle = y1 + box_height / 2
            if y1 != y2:
                x = x1 + box_width / 2
                arrow(canvas, x, y1 - 3, x, y2 + box_height + 3)
            elif x2 > x1:
                arrow(canvas, x1 + box_width + 3, middle, x2 - 3, middle)
            else:
                arrow(canvas, x1 - 3, middle, x2 + box_width + 3, middle)


def page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Serif", 9)
    canvas.setFillColor(INK)
    canvas.drawCentredString(WIDTH / 2, 30, str(doc.page))
    canvas.restoreState()


frames = csv("selected_frames.csv")
experiments = {r["experiment_id"]: r for r in csv("experiments.csv")}
validation = sorted(csv("validation_results.csv"), key=lambda r: float(r["validation_mae"]))
results = csv("test_results.csv")
metrics = csv("test_metrics.csv")

# Başlık
p(TITLE, "title")
p("Emircan Demir (264309006)", "meta")
p("Sayısal Görüntü İşleme, Yüksek Lisans Ara Sınav Projesi", "meta")
p(f"Kaynak kod ve deney kayıtları: {link(REPO, REPO_LABEL)}", "meta")
story.append(Spacer(1, 8))
story.append(HRFlowable(width="100%", thickness=0.5, color=INK, spaceAfter=4))

section("1. Giriş ve Problem Tanımı")
p("Floresan görüntüde parlak çekirdekleri eşikle ayırmak kolay görünse de aynı karede bazı çekirdekler arka plana yakın kalıyor. Parlak çekirdeklerin içinde de birden fazla bağlı parça oluşabiliyor. Bu çalışmada çekirdekleri klasik görüntü işleme adımlarıyla ayırdım ve her karedeki hücre sayısını referansla karşılaştırdım.")
p("Yoğunluk dönüşümlerini, filtreleri, eşikleme yöntemlerini ve morfolojik işlemleri kontrollü deneylerle karşılaştırdım. Yöntemi ayrı doğrulama karelerinde seçtim. Bağımsız testte hem kare başına sayım hatasını hem de üç kısa dizide gerçek sayının değişimini ne kadar izleyebildiğini ölçtüm.")

section("2. Veri Seti ve Deneysel Tasarım")
p("Cell Tracking Challenge’ın Fluo-N2DH-GOWT1 eğitim arşivindeki 01 ve 02 sekanslarını kullandım [1, 2]. Veri, GFP ile işaretlenmiş fare kök hücresi çekirdeklerini içeriyor. Her sekans 92 adet 1024×1024, tek kanallı 8 bit TIFF kareden oluşuyor. Piksel boyutu 0,240 × 0,240 µm, ardışık kareler arası süre 5 dakika [1].")
p("Öğrenci numaramın son beş hanesine 2026 ekledim (09006 + 2026 = 11032). Python’da aynı seed ile önce Sekans 01’den beş doğrulama karesi, ardından her doğrulama karesinden en az beş ara kare uzakta olan 10 geliştirme karesi seçtim. Sekans 02’den başlangıçlarını rastgele seçtiğim üç beşli blok aldım. Bloklar arasında en az beş kare boşluk bıraktım. Seçilen indeksler Tablo 1’de yer alıyor.")
split_rows = []
for group, block, label in [
    ("development", "", "Geliştirme"), ("validation", "", "Doğrulama"),
    ("test", "1", "Test, blok 1"), ("test", "2", "Test, blok 2"), ("test", "3", "Test, blok 3"),
]:
    subset = [r for r in frames if r["group"] == group and r["test_block"] == block]
    split_rows.append((label, subset[0]["sequence"], len(subset),
                       ", ".join(Path(r["filename"]).stem for r in subset)))
table(1, "Veri grupları ve rastgele seçilen kareler.", ("Grup", "Sekans", "Adet", "Kareler"),
      split_rows, (0.18, 0.11, 0.08, 0.63), left=(0, 3))
p("Gerçek sayıyı her karede GT/TRA maskesindeki farklı pozitif kimliklerden elde ettim. Etiketleri <i>man_track.txt</i> dosyasındaki etkin kimliklerle karşılaştırdım ve 30 karenin tamamında eşleşme gördüm. GT/SEG daha az çekirdeği işaretlediği için sayımda TRA kullandım [3].")
p("Kareleri ayar denemesi, aday seçimi ve son değerlendirme için sırasıyla kullandım. Sekans 02’nin blok dışındaki 77 karesini etiketsiz olarak yalnız görüntü özelliklerini tanımlamak için inceledim.")

section("3. Yöntem ve Pipeline Tasarımı")
sub("Başlangıç yöntemi")
p("E03 baseline, ham görüntüye Otsu eşiği uyguluyor. Otsu, iki yoğunluk sınıfı arasındaki varyansı en büyük yapan global eşiği seçiyor [4]. İkili maskede çapraz komşular dahil 8 komşulukla bağlı bölgeleri etiketleyip alanı en az 50 piksel² olanları saydım.")
p("Alan filtresi yokken geliştirme MAE’si 780,1’di. Alt sınırı 20, 50 ve 100 piksel² yaptığımda sırasıyla 13,7, 4,8 ve 7,3 elde ettim. Bu yüzden 50 piksel² seçtim. Geliştirme ST maskelerinde 225 çekirdeğin medyan alanı 2.979 piksel² idi. Alan filtresinin ölçeği çekirdeğin tamamından çok, eşiklemeden arta kalan küçük parçaları elemek için uygun.")
p("Geliştirmedeki 225 ST bölgesinden 122’sinin ortalama yoğunluğu kendi karesinin Otsu eşiğini aşmadı. Yerel kontrast ve adaptif eşik denemelerinin gerekçesi bu gözlemdi. Ayrı bir veri tanımı olarak P99,9, geliştirme karelerinde 130–157, Sekans 02’nin test dışı karelerinde 49–55 aralığındaydı.")
sub("Denediğim işlemler")
p("Yüzdelik germe (P1 ve P99,9), global histogram eşitleme ve CLAHE [5] ile yoğunluğu değiştirdim. Gaussian 3×3 ve 5×5, median 3×3 ve 3×3 keskinleştirme denedim. Sabit eşik taramasını, farklı maske üreten gri seviyelerden oluşturdum. Adaptif Gaussian eşikte her piksel, komşuluğunun ağırlıklı ortalamasından C çıkarılarak bulunan eşiği geçerse ön plana alınıyor [6].")
p("İkili maskede erosion, dilation, opening ve closing için 3×3 elips, opening ve closing için ayrıca 5×5 elips kullandım. Closing önce genişletme, sonra aşındırma yaparak küçük boşlukları kapatabiliyor [6]. Watershed başlangıç noktalarını ön planın Öklid uzaklık dönüşümündeki tepelerden seçtim [7].")
sub("Doğrulamaya giren üç aday")
p(f"<b>E92</b> ham görüntü, Gaussian 5×5 ve sabit eşik 8. <b>E29</b> ham görüntü, Gaussian 5×5 ve adaptif Gaussian eşik (151×151, C = {MINUS}5). İkisinde de morfoloji yok. <b>E67</b> CLAHE, Gaussian 5×5, adaptif Gaussian eşik ve closing kullanıyor. Üç adayın sayımı da 8 komşuluk ve 50 piksel² alt sınırını kullanıyor.")
story.append(KeepTogether([
    Spacer(1, 4),
    PipelineDiagram(),
    Paragraph("<b>Şekil 1.</b> Doğrulamada seçilen E67’nin işlem sırası ve etkin parametreleri.",
              STYLES["caption"]),
]))
p("Şekil 1’de CLAHE yerel kontrastı değiştiriyor, Gaussian filtre piksel düzeyindeki dalgalanmaları yumuşatıyor. E67’nin yerel eşiği, 151×151 penceredeki ağırlıklı ortalamanın 8 gri seviye üstünde. En son closing ve alan filtresi uygulanıyor. Sayımdan önce watershed adımı kullanılmadı.")

section("4. Deneysel Karşılaştırmalar ve Parametre Analizi")
p("Geliştirme notebook’unda 94 konfigürasyon ve ayrı taramada 205 farklı maske üreten sabit eşik değerlendirdim. Tablo 2’de her satırın kontrolü ve o kontrole göre değişen ayar bulunuyor. İki ayrı bileşenle örtüşen aynı TRA kimliğini bir kez bölünmüş saydım. Bu ölçüm, aynı mutlak sayım hatasına sahip maskeleri ayırmama yardım etti.")
comparison = [
    ("E03", "Alan sınırı 0 → 50 px² (ham Otsu baseline)"),
    ("E05", "Gaussian 3×3"), ("E06", "Gaussian 5×5"), ("E07", "Median 3×3"),
    ("E08", "Keskinleştirme 3×3"),
    ("E11", "Yüzdelik germe (P1, P99,9)"), ("E16", "Global histogram eşitleme"),
    ("E21", "CLAHE (clip limit 2,0; 8×8)"), ("E24", "Otsu → sabit eşik 11"),
    ("E29", f"Adaptif eşikte C: {MINUS}3 → {MINUS}5 (pencere 151)"),
    ("E45", f"Adaptif eşikte C: {MINUS}3 → {MINUS}8 (pencere 151)"),
    ("E47", "Dilation, 3×3 elips"), ("E59", "Closing elipsi 3×3 → 5×5"),
    ("E65", "Closing, 3×3 elips"), ("E67", "Closing elipsi 3×3 → 5×5"),
    ("E68", "5×5 opening sonrasına 5×5 closing"),
    ("E69", "5×5 closing sonrasına 5×5 opening"),
    ("E72", "Watershed, tepe aralığı en az 24 px"),
    ("E81", f"Adaptif pencere 201 → 251 (C = {MINUS}8)"),
    ("E84", "Minimum alan 50 → 200 px²"),
    ("E92", "Sabit eşik 11 → 8"), ("E94", "Sabit eşik 11 → 28"),
]
p("Ham Otsu’da Gaussian 3×3’ten 5×5’e geçince MAE 5,9’dan 4,5’e indi. Median 3×3, 3,7 ile bu filtre grubunun en düşük MAE’sini verdi. Keskinleştirme ise 116 işareti kaçırdı ve 53 işareti böldü. Ham Otsu’da kaçan çekirdeklerin yanında çok sayıda parça kalması, yalnız sayım hatasına bakarak verilecek kararı etkiliyor.")
p("E47’nin 1,4 MAE’sine rağmen 227 işaretin 72’si kaçtı. Sabit eşik 11 ve 28’in MAE’si aynı (1,6), fakat 11 ile bulunan işaret sayısı 198, 28 ile 152. Bu nedenle aday listesinde sayım hatasıyla birlikte örtüşmeyi de kullandım.")
p(f"Adaptif 151, C = {MINUS}8 ayarına göre daha büyük pencere ve daha negatif C ile yaptığım beş ek denemede MAE 2,1–3,8 aralığında kaldı. E24’te alan sınırı 200 piksel²’ye çıkınca bulunan işaret 198’den 196’ya, bölünen 18’den 3’e indi. MAE 1,6’dan 2,7’ye çıktı. E59’a watershed ekleyince bulunan sayı sabit kaldı, bölünen işaret 6’dan 21’e çıktı.")
table(2, "Kontrollü deneylerin geliştirme sonuçları.",
      ("Deney", "Kontrol", "Kontrole göre değişen ayar", "MAE", "Bulunan", "Bölünen"),
      [(key, (r := experiments[key])["control_id"], description, dec(r["development_mae"], 1),
        r["detected_markers"], r["split_markers"]) for key, description in comparison],
      (0.10, 0.10, 0.50, 0.09, 0.105, 0.105), left=(0, 2), size=8.8, bold_rows=(0, 14),
      foot="Kalın satırlar baseline (E03) ve seçilen yöntem (E67). Bulunan ve bölünen sütunları 10 karedeki toplam 227 TRA işaretine dayanıyor. Kontrollerin tam ayarları <i>experiments.csv</i> dosyasında.")
figure(2, "yogunluk_donusumleri.png",
       "Sekans 01 t047. Yoğunluk dönüşümleri aynı 0–255 aralığında gösteriliyor. Alt sırada her dolu gri seviyenin piksel oranı logaritmik ölçekte.",
       max_height=205)
p("Şekil 2’de ham histogramda aralıklı seviyeler görülüyor. Bu boşluklar yüzünden bir grup sabit eşik aynı maskeyi üretiyor. t047’de global eşitleme 113 dolu seviyeyi 26’ya indirdi. Gaussian 5×5 ve Otsu sabitken eşitleme 69 işaretsiz bileşen üretti. CLAHE ile bulunan işaret 141’den 158’e, bölünen 26’dan 12’ye değişti. Kaçan ve bölünen işaretler sayımda daha az dengelendiği için MAE 4,5’ten 5,5’e yükseldi.")
figure(3, "rapor_sekil_3.png",
       "Sekans 01 t047’nin aynı kırpımı. Üst sırada aynı ön işlemle üç eşik, alt sırada aynı adaptif maskeye uygulanan closing seçenekleri var. Gösterilen maskelerde 8 komşuluk ve 50 px² alan sınırı kullanıldı. n, tam karenin sayımı.")
p("Şekil 3’te sabit ve adaptif eşiklerin koruduğu zayıf bölgeler ile closing’in etkisi görülüyor. E45’ten E67’ye geçince bölünen işaret 19’dan 9’a düştü, ancak MAE 1,6’dan 2,0’a ve işaretsiz bileşenler 10’dan 14’e çıktı. 5×5 elipsle önce opening sonra closing uygulandığında MAE 2,8, sıra tersine çevrildiğinde 2,0 oldu.")

section("5. Doğrulama ve Nihai Yöntemin Belirlenmesi")
p("Geliştirmede aday havuzuna en az %80 TRA örtüşmesi olan ve uygun en iyi MAE’nin en fazla 0,5 üzerinde kalan ayarları aldım. 0,5 MAE, 10 karede toplam beş hücrelik hata farkına denk geliyor. Benzer ayarlar arasından daha çok işaret bulan ve daha az işaret bölen ayarları öne aldım. Her yoğunluk ve eşikleme ailesinden bir temsilciyle E92, E67 ve E29’u doğrulamaya taşıdım.")
table(3, "Beş doğrulama karesinde üç adayın performansı.",
      ("Aday", "MAE", "RMSE", "Ort. süre (ms)", "Adım", "Bulunan / 111", "Bölünen"),
      [(r["experiment_id"], dec(r["validation_mae"]), dec(r["validation_rmse"], 3),
        dec(r["mean_processing_ms"]), r["pipeline_steps"], r["detected_markers"], r["split_markers"])
       for r in validation],
      (0.12, 0.12, 0.13, 0.21, 0.10, 0.17, 0.15), bold_rows=(0,),
      foot="Aynı beş kare kullanıldı. Süre, TIFF okuma hariç tek çalıştırmanın kare başına ortalaması.")
p("Tablo 3’te E67’nin MAE’si 1,60 ile en düşük. E92, beş karenin dördünde daha yüksek mutlak hata verdi. İki adayın toplam mutlak hatası 8 ve 14. Sıralamada önce MAE, eşitlikte sırasıyla RMSE, ortalama süre ve işlem adımı sayısını kullandım. Sonraki ölçütlere gerek kalmadı.")
figure(4, "rapor_sekil_4.png",
       "Sekans 01 t057’de E67’nin ara çıktıları. Tam karede 21 bileşen tutuldu ve TRA referansı da 21. Son panelde renkler bileşenleri ayırt etmek için kullanıldı.")
p("Şekil 4’te üst sıra gri seviye işlemlerini gösteriyor. Alt sırada adaptif eşikle oluşan maskenin closing sonrası bağlantıları ve alan filtresinden kalan bileşenler var. Bu karede toplam doğru çıktı. Bileşenlerin konumunu ve sınırlarını toplamdan ayrı değerlendirdim.")
p("Nihai E67 ve E03 ayarlarını <i>final_pipeline.json</i> dosyasına yazdım. Her ikisinin 15 ham karedeki tahminlerini ve sürelerini <i>test_predictions_locked.csv</i> dosyasında sakladım. Bu iki dosya 2b75459 commit’iyle GitHub’a çıktı. Test değerlendirmesini, kilitteki dosya özetlerini ve 30 sayımı tekrar doğruladıktan sonra yaptım.")

section("6. Bağımsız Test Sonuçları")
p("Testte işaretli hata, tahminden gerçek sayının çıkarılmasıyla hesaplandı. MAE mutlak hataların, Bias işaretli hataların ortalaması. RMSE, hata karelerinin ortalamasının karekökü. Tam sayım oranı, hatası sıfır olan karelerin oranını veriyor. Tablo 4 kare sonuçlarını, Tablo 5 iki yöntemin özetini gösteriyor.")
table(4, "Sekans 02’de 15 test karesinin gerçek ve tahmin edilen sayıları.",
      ("Blok", "Kare", "Gerçek", "E03 tahmin", "E67 tahmin", "E03 mutlak hata", "E67 mutlak hata"),
      [(r["test_block"], Path(r["filename"]).stem, r["reference_count"], r["baseline_count"],
        r["final_count"], r["baseline_abs_error"], r["final_abs_error"]) for r in results],
      (0.08, 0.13, 0.11, 0.16, 0.16, 0.18, 0.18), left=(), size=8.9, rules_after=(4, 9))
table(5, "Bağımsız testte iki yöntemin özet performansı.",
      ("Yöntem", "MAE", "RMSE", "Bias", "Tam doğru", "Ort. süre (ms)"),
      [(("Baseline" if r["method"] == "baseline" else "Nihai") + f" ({r['experiment_id']})",
        dec(r["mae"]), dec(r["rmse"], 3), dec(r["bias"], 2, sign=True),
        f"%{dec(100 * float(r['exact_count_accuracy']))}", dec(r["mean_processing_ms"]))
       for r in metrics],
      (0.23, 0.11, 0.12, 0.13, 0.19, 0.22), bold_rows=(1,),
      foot="Tam doğru kare sayısı E03 için 0/15, E67 için 1/15. Süreler kilit sırasında kaydedildi. Disk okuma hariç ve makineye bağlı.")
p("E67, 15 karenin 11’inde E03’ten az hata yaptı. Test MAE’si 5,93’ten 3,67’ye, RMSE 6,245’ten 4,919’a indi. E03 bütün karelerde eksik saydı. E67’de bias +3,13’e döndü ve ortalama süre yaklaşık dört katına çıktı. Pozitif bias, özellikle üçüncü bloktaki fazla sayımları yansıtıyor.")
p("E67 doğrulamada 1,60 MAE ve 1,897 RMSE verdi. Bunlar testte 3,67 ve 4,919’a yükseldi. Ortak kare kullanmadığım için bu farkı, Sekans 01’de seçilen ayarların Sekans 02’ye taşınmasındaki bir performans düşüşü olarak yorumladım. Ardışık kareler benzer içerik taşıdığından 15 kareyi 15 bağımsız tekrar gibi değerlendirmedim.")
sub("Üç blokta ardışık sayımlar")
p("<b>Blok 1 (t000–t004).</b> Şekil 5’te referans 25’ten 24’e iniyor. E67 ilk üç karede en fazla bir hücre yanıldı. Referans t003’ten t004’e sabit kaldığı halde E67 25’ten 27’ye çıktı. Blok MAE’si E03 için 5,0, E67 için 1,2.")
p("<b>Blok 2 (t012–t016).</b> Gerçek sayı 23’ten 22’ye inip sabit kaldı. t012–t013 geçişinde E67 tahmini 21’den 26’ya çıktı. Kaçan işaret sabitken bölünmeden gelen ek bileşen 2’den 6’ya, işaretsiz bileşen 0’dan 2’ye çıktı. E03 de referans sabitken t015–t016 arasında 16’dan 21’e yükseldi. E03 ve E67’nin blok MAE’leri 5,6 ve 2,2.")
p("<b>Blok 3 (t087–t091).</b> Referans 30’dan 28’e inerken E67 35, 40, 33, 38 ve 37 saydı. t088–t089 arasında E67’nin bölünmeden gelen ek bileşen sayısı 14’ten 7’ye indi, işaretsiz bileşen 2’den 3’e çıktı ve kaçan işaret sayısı sabit kaldı. Gerçekte bir hücre azaldığı halde tahminde yedi hücrelik düşüş oldu. Blok MAE’si E03 için 7,2, E67 için 7,6.")
figure(5, "test_zamansal_bloklar.png",
       "Sekans 02. Her panelde aynı ölçek kullanıldı. Çizgiler sadece kendi beş karelik bloğu içinde ardışık tahminleri bağlıyor.")

section("7. Tartışma ve Sonuç")
p("E67’nin toplam kaçırdığı TRA işareti E03’teki 194’ten 73’e indi. Buna karşılık bölünen işaret 38’den 43’e, işaretsiz bileşen 20’den 31’e çıktı. Ölçtüğüm iyileşme, kaçan işaretlerin azalması ve toplam MAE’nin düşmesi. Parçalanma ise özellikle son blokta sayımı yukarı çekti.")
p("Geliştirme ve doğrulamada gerçek sayılar 20–25, son test bloğunda 28–30 aralığında. E67’nin bölünmelerden gelen ek bileşen sayısı ilk iki blokta 17 ve 19, üçüncüde 53. E67 yalnız bu blokta baseline’ın gerisinde kaldı. Sekans 02 ayrıca daha soluk: P99,9 değeri bu sekansın test dışı karelerinde 49–55, Sekans 01’in geliştirme karelerinde 130–157. Bölüm 6’daki doğrulama–test farkında bu parlaklık farkının da payı olabilir. Yoğunluk, parlaklık ve çekirdek görünümü birlikte değiştiği için bu örneklem üç etkiyi ayrı ayrı ölçmeye yetmiyor.")
p("<b>t002, tam sayım.</b> Şekil 6’da E67 sayımı 25 ile gerçek sayıya eşit. Yine de beş işaret kaçmış, üç ek parça ve iki işaretsiz bileşen toplamı yeniden 25’e taşımış. <b>t088, fazla sayım.</b> E67 30 yerine 40 saydı. Altı işaret kaçtı, bölünmeler 14 ek bileşen üretti ve iki bileşen işaretsiz kaldı.")
p("<b>t013, zorlayıcı geçiş.</b> Ham görüntüde Otsu eşiği 15 iken 22 TRA işaretinin 12’sinin ortalama parlaklığı bu eşiği geçmiyor. E03 14, E67 26 saydı. E67 daha fazla soluk işareti yakaladı, fakat birden fazla parçaya ayrılan çekirdekler nedeniyle fazla saydı.")
p("Farklı mikroskop ölçeğinde 151 piksellik pencere ve 50 piksel² alt sınırı farklı fiziksel boyutlara karşılık gelir. Başka sekanslarda piksel ölçeğine duyarlı alan ve pencere ayarlarını, ayrıca çekirdek içi parçalanmayı azaltacak adımları yeni geliştirme verisinde sınamak gerekir. Bu çalışmanın sonucu, verilen 15 kare için geçerli.")
figure(6, "test_sayim_ornekleri.png",
       "Aynı test karelerinde ham görüntü, E03 ve E67. Mavi çizgiler kalan bileşen sınırlarını, daireler kaçan ve üçgenler bölünen TRA işaretlerini gösteriyor.",
       max_height=470)

section("8. Kaynakça")
references = [
    f"[1] Cell Tracking Challenge. <i>2D+Time Datasets</i>, Fluo-N2DH-GOWT1. "
    f"{link('https://celltrackingchallenge.net/2d-datasets/', 'Veri seti açıklaması')}; "
    f"{link('https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip', 'eğitim arşivi')}.",
    f"[2] Maška, M., Ulman, V., Delgado-Rodriguez, P. vd. (2023). The Cell Tracking Challenge: 10 years "
    f"of objective benchmarking. <i>Nature Methods</i>, 20, 1010–1020. "
    f"{link('https://doi.org/10.1038/s41592-023-01879-y', 'doi:10.1038/s41592-023-01879-y')}.",
    f"[3] Cell Tracking Challenge. <i>Reference Annotations</i>. "
    f"{link('https://celltrackingchallenge.net/annotations/', 'GT/TRA ve SEG açıklaması')}.",
    f"[4] Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. "
    f"<i>IEEE Transactions on Systems, Man, and Cybernetics</i>, 9(1), 62–66. "
    f"{link('https://doi.org/10.1109/TSMC.1979.4310076', 'doi:10.1109/TSMC.1979.4310076')}.",
    f"[5] Pizer, S. M. vd. (1987). Adaptive histogram equalization and its variations. "
    f"<i>Computer Vision, Graphics, and Image Processing</i>, 39(3), 355–368. "
    f"{link('https://doi.org/10.1016/S0734-189X(87)80186-X', 'doi:10.1016/S0734-189X(87)80186-X')}.",
    f"[6] OpenCV. <i>Image Processing</i> belgeleri: "
    f"{link('https://docs.opencv.org/4.x/d7/d1b/group__imgproc__misc.html', 'adaptif eşikleme')}; "
    f"{link('https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html', 'morfolojik işlemler')}; "
    f"{link('https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html', 'histogram eşitleme ve CLAHE')}.",
    f"[7] scikit-image. <i>Watershed segmentation</i>. "
    f"{link('https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html', 'Uzaklık dönüşümüyle watershed örneği')}.",
]
for reference in references:
    p(reference, "reference")

section("Ek. Kaynak Kod ve Yeniden Çalıştırma")
p(f"GitHub deposu: {link(REPO, 'EmircanDemirTR/gowt1-hucre-sayimi')}")
p("Eğitim arşivini açıp <i>Fluo-N2DH-GOWT1/</i> klasörünü depo köküne, <i>main.ipynb</i> ile aynı dizine koy. Python 3.12 ortamında <i>python -m pip install -r requirements.txt</i> komutunu çalıştır. Jupyter’de sırasıyla <i>main.ipynb</i>, <i>development.ipynb</i>, <i>validation.ipynb</i> ve <i>test_evaluation.ipynb</i> defterlerini çalıştır. Birim testleri <i>python -m unittest discover -s tests</i> komutuyla çalışır.")
p("Bu rapor <i>rapor/</i> klasöründeki iki betikle üretildi. <i>python -m pip install -r rapor/requirements.txt</i> komutundan sonra önce <i>rapor/rapor_sekilleri.py</i>, ardından <i>rapor/teknik_rapor.py</i> çalıştırılır. Şekiller veri seti görüntüsü içerdiği için PDF ve görseller depoda yok; betikler onları yerel <i>outputs/</i> klasörüne yazar.")
p("Projede OpenCV 5.0.0.93, NumPy 2.5.3, scikit-image 0.26.0 ve Matplotlib 3.11.2 kullanıldı. Tam sürüm listesi depodaki <i>requirements.txt</i> dosyasında. Test tahminleri 2b75459 commit’inde, sonuç ve metrik tabloları d87dc8e commit’inde. Orijinal kareler ve maskeler eğitim arşivinden alınır.")

doc = SimpleDocTemplate(
    str(PDF), pagesize=A4, leftMargin=SIDE_MARGIN, rightMargin=SIDE_MARGIN,
    topMargin=58, bottomMargin=56, title=TITLE, author="Emircan Demir",
    subject="Sayısal Görüntü İşleme, Yüksek Lisans Ara Sınav Projesi",
)
doc.build(story, onFirstPage=page_number, onLaterPages=page_number)
print(PDF)
