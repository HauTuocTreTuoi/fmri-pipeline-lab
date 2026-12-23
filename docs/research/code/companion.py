"""Build the short, linked figure companion after figures.py."""
from pathlib import Path
import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

fonts=Path(matplotlib.get_data_path())/"fonts"/"ttf"
for face in ("DejaVuSerif","DejaVuSans"):
    for variant in ("","-Bold"):
        pdfmetrics.registerFont(TTFont(face+variant,str(fonts/(face+variant+".ttf"))))
    pdfmetrics.registerFontFamily(face,normal=face,bold=face+"-Bold",italic=face,boldItalic=face+"-Bold")

from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

BASE=Path(__file__).resolve().parents[1]
WEB="https://github.com/HauTuocTreTuoi/fmri-pipeline-lab/blob/main/docs/research/"
RAW="https://raw.githubusercontent.com/HauTuocTreTuoi/fmri-pipeline-lab/main/docs/research/reading/"
W,H=612,792
L,R=44,568
width=R-L
out=BASE/"reading"/"Research_companion.pdf"
c=Canvas(str(out),pagesize=(W,H),pageCompression=1,invariant=1)
c.setTitle("Reproducing fMRI predictions | A guide to the experiments")
c.setAuthor("fMRI Pipeline Lab")
c.setSubject("ADHD-200: two archived cohorts and a public cross-CPU comparison")
page=0
top=0
def text(x,y,s,size=11,font="DejaVuSans",gray=0,align="left"):
    c.setFont(font,size)
    c.setFillGray(gray)
    f=c.drawString if align=="left" else c.drawRightString
    f(x,H-y,s)

def line(y,gray=.55,weight=.5):
    c.setLineWidth(weight)
    c.setStrokeGray(gray)
    c.line(L,H-y,R,H-y)

def page_start(section,title):
    global top,page
    page+=1
    key="p"+str(page)
    c.bookmarkPage(key)
    c.addOutlineEntry(title,key,level=0)
    text(L,31,"fMRI PIPELINE LAB     /     "+section.upper(),9,"DejaVuSans-Bold",.25)
    text(R,31,"23 December 2026     /     "+str(page)+" of 7",9,"DejaVuSans",.26,"right")
    line(42,.18,.7)
    assert c.stringWidth(title,"DejaVuSerif-Bold",19)<width,title
    text(L,75,title,19,"DejaVuSerif-Bold")
    top=89

def paragraph(s,style="plain",gap=9):
    global top
    font,size,leading,shade={"plain":("DejaVuSerif",11.1,15.2,.08),"caption":("DejaVuSans",9.6,13,.22),
                          "h":("DejaVuSans-Bold",12.2,15.8,.04),"lead":("DejaVuSerif",12.3,16.8,.08)}[style]
    fmt=ParagraphStyle("copy",fontName=font,fontSize=size,leading=leading,
                       textColor=(shade,shade,shade),spaceAfter=0)
    p=Paragraph(s,fmt)
    _,height=p.wrap(width,H)
    p.drawOn(c,L,H-top-height)
    top+=height+gap

def graph(name,maxheight):
    global top
    im=ImageReader(str(BASE/"figures"/(name+".png")))
    w,h=im.getSize()
    scale=min(width/w,maxheight/h)
    c.drawImage(im,L+(width-w*scale)/2,H-top-h*scale,w*scale,h*scale)
    top+=h*scale+7

def table(head,rows,cols):
    global top
    line(top,.2,.75)
    for i,row in enumerate([head]+rows):
        font="DejaVuSans-Bold" if i==0 else "DejaVuSans"
        for j,(s,x) in enumerate(zip(row,cols)):
            text(L+x,top+14,s,9.5,font,0,"right" if j else "left")
        top+=21
        line(top,.25 if i==0 else .77,.55)
    top+=12

def footer(slide,report,section):
    global top
    print("Page",page,"content ends at",round(top-8))
    if top-8>730: raise ValueError("Page overflow")
    line(741,.25,.6)
    links=[(L,"Presentation  /  slide "+str(slide),RAW+"ADHD_fMRI_Two_Archives.pdf#page="+str(slide)),
           (L+178,"Report  /  page "+str(report),RAW+"NYU_fMRI_Reproducibility_Report.pdf#page="+str(report)),
           (L+322,"Results and sources",WEB+"RESULTS.md#"+section),
           (R-47,"Analysis",WEB+"code/README.md")]
    for x,t,u in links:
        text(x,760,t,8.7,"DejaVuSans",.18)
        w=c.stringWidth(t,"DejaVuSans",8.7)
        c.linkURL(u,(x,H-763,x+w,H-748),relative=0,thickness=0)
        c.setStrokeGray(.45)
        c.setLineWidth(.4)
        c.line(x,H-762,x+w,H-762)
    c.showPage()

page_start("Original 40 and NYU 226","What did the original score depend on?")
paragraph("The original classifier got <b>30 of 40</b> diagnoses right from saved features. Rebuilding the two-dimensional map from the original regional signals reduced that to <b>21 of 40</b>. The participants and test groups stayed fixed.","lead",12)
paragraph("Where the calculation restarted","h",4)
graph("restart",207)
paragraph("The first three rows use the paper's checkpoints. The last two start with the same refitted signals on two systems. The dashed line marks 50% for the balanced sample.","caption",14)
paragraph("What happened in the larger NYU sample?","h",6)
paragraph("We compared the same four feature sets across 200 five-fold partitions of 226 people. Each person had one held-out prediction per partition. The 45,200 predictions therefore reuse the same 226 participants.")
table(["Features","Accuracy","ROC AUC","Correct / 45,200"],[
    ["All 210 correlation entries","57.12%","0.555","25,817"],
    ["Two PDE coefficients","51.94%","0.491","23,476"],
    ["Correlations selected in training folds","53.87%","0.545","24,349"],
    ["Correlations selected using all labels*","72.20%","0.804","32,634"]],[0,306,398,521])
paragraph("* The last row used the test labels to choose features. Its score is optimistic. The training-only row extends the earlier 10-repeat check to all 200 partitions.","caption",11)
paragraph("<b>Reading the results.</b> Always predicting ADHD would give 123/226, or 54.42% accuracy. Full connectivity had the highest accuracy among models that kept test labels out of selection. Its AUC of 0.555 indicates weak separation.")
footer(11,5,"original-40")

page_start("NYU 226   /   Discrimination","How well did each model rank participants?")
paragraph("Each curve shows the trade-off as the classification threshold changes. Moving right means more controls are classified as ADHD. Moving up means more participants with ADHD are identified.","lead",8)
graph("roc",412)
paragraph("Mean receiver operating characteristic (ROC) curves across 200 partitions of the same 226 participants. The diagonal represents chance ranking. The shaded area is the mean ROC AUC. The axes have the same scale in every panel.","caption",13)
paragraph("<b>Accuracy</b> counts correct classifications at the model's decision rule. <b>AUC</b> measures how often an ADHD participant receives a higher score than a control, with half credit for a tie. AUC of 0.5 indicates chance ranking.")
paragraph("Panel D demonstrates leakage. Panel C repeats selection using only training labels. Even then, shared brain maps were estimated across the cohort, so these remain exploratory estimates.")
footer(16,3,"nyu-226")

page_start("Validation   /   Matched splits","Why did selected correlations score 72%?")
paragraph("The original feature ranking used all 226 diagnoses, including those of people later tested. We repeated feature selection separately in each training fold while keeping the test groups the same.","lead",12)
graph("selection",220)
paragraph("Each thin line connects the two ways of selecting features on one partition. Black points show means. Accuracy and AUC fell on all 200 matched partitions. The mean losses were 18.33 percentage points and 0.258 AUC units.","caption",12)
paragraph("How much did the choice of test groups matter?","h",5)
graph("partitions",172)
paragraph("PDE features were held fixed within each row. Boxes span the middle half of scores, vertical lines mark medians and whiskers span the observed range. Numbers on the right are means. The 200 partitions measure sensitivity to splitting the same people.","caption",10)
paragraph("The refitted 40-person table averaged 47.80% and never exceeded 65%. Rearranging who was tested together did not recover the original 75%.")
footer(17,4,"selection")

page_start("Public 40   /   Matched UMAP input","How did the UMAP embedding change?")
paragraph("Each point in the original calculation represented one time frame, described by 20 signals. Both computers received the same 6,683 frames from 40 people. They used seed 42, 31 neighbors and one thread.","lead",9)
graph("umap",386)
paragraph("A and B show native maps. C is the common result under the controlled settings. D and E align the native maps to C by shifting, rotating or reflecting without rescaling. F shows where their displayed counts differ. Axes are learned, unitless coordinates. Bins below three frames are hidden.","caption",12)
paragraph("<b>What survives alignment?</b> The overall shapes remain similar, yet 306 of 336 occupied bins have different counts. Sampled distances also differ. The bin count cannot tell us how many people changed classification.")
paragraph("The first measured difference was in the weights of the neighbor graph. The links themselves matched. These are public data with different preprocessing from the original 40-person study.")
footer(6,7,"umap")

page_start("Windows and Colab","Similar averages hid changed predictions")
paragraph("Windows and Colab started with matching regional signals. Both sets of extracted features were scored on the same computer using the same folds. On NYU, the mean PDE accuracies were 51.94% and 52.12%.","lead",12)
graph("agreement",182)
paragraph("The two middle segments count cases where only one environment gave the correct prediction. NYU includes 200 test appearances per person. The original 40 used one partition.","caption",11)
paragraph("On NYU, Colab gained 4,160 correct decisions and lost 4,076. A net gain of 84 masks <b>8,236 disagreements</b> (18.22%). At least one prediction changed for 189 of 226 people. For the original 40, 19 predictions changed. Both connectivity models kept their predictions when regional inputs were fixed.",gap=12)
paragraph("What did 50 hosted runs return?","h",4)
graph("hosts",184)
paragraph("A separate public experiment repeated the same split. The PDE results clustered at 45%, 50% and 60%. Both connectivity accuracies were constant. Hosts differed in software dispatch as well as processor model. This comparison cannot isolate a vendor effect.","caption")
footer(13,6,"agreement")

page_start("Public cohorts   /   Numerical controls","What made the calculation repeatable?")
paragraph("The random seed controls sampling. It cannot fix how libraries round arithmetic. A fixed numerical profile gave identical results at all 22 recorded checkpoints within each public cohort on the Linux hosts tested.","lead",11)
paragraph("Five numerical profiles, three runs per profile and cohort","h",5)
graph("profiles",181)
paragraph("Filled points show five-fold accuracy. Open circles show leave-one-out accuracy. A ring around a dot means the two agree. The reference used one thread, a generic Numba target, Haswell OpenBLAS, restricted NumPy dispatch and fixed UMAP curve constants.","caption",13)
paragraph("Would changing the seed be enough?","h",4)
graph("seeds",176)
paragraph("Public 40. Round down and round up refer to the frequency cutoff used to filter the signals. Each panel uses the same folds. None of the six combinations of seed and cutoff gave the same accuracy on all three platforms.","caption",10)
paragraph("Choose the numerical profile for reproducibility. Selecting a computer because it gave the highest observed accuracy would bias the evaluation.")
footer(15,8,"numerical-controls")

page_start("Interpretation   /   Next experiment","What should we test next?")
paragraph("The classifier uses two coefficients measuring how a fitted surface changes along one UMAP axis. People with identical coefficient pairs cannot be distinguished by a fixed classifier using only those two numbers.","lead",11)
graph("zero-pairs",180)
paragraph("The first three rows use archived features. The last two use the independent public solver under the controlled settings. The different inputs and solvers prevent a direct hardware comparison across the horizontal rule.","caption",13)
paragraph("Can model tuning solve the problem?","h",5)
paragraph("On frozen NYU features, tuning the classifier raised balanced accuracy for the PDE pair from 49.01% to 49.75%. In a separate search over 5,184 public connectivity configurations, the selected model reached 80% on 40 development participants. It classified only 80 of 159 different NYU participants correctly (50.31%, AUC 0.473).",gap=14)
paragraph("A stronger test","h",6)
paragraph("<b>1. Lock the evaluation first.</b> Reserve a participant-disjoint test sample. The original 40 and archived NYU 226 share eight people. Treat the current results as development evidence.")
paragraph("<b>2. Learn features using training subjects only.</b> Fit the group maps, embedding, selection and tuning inside training data. Keep the test labels hidden until all settings are fixed.")
paragraph("<b>3. Report both kinds of evidence.</b> Evaluate accuracy and ROC AUC on the locked sample. Separately report agreement for the same people on different machines and record the first stage where the calculations differ.")
paragraph("The 21 original slides and 12-page report are preserved. This companion adds the measured UMAP comparison and the full 200-repeat selection check. For research and teaching only.","caption")
footer(21,10,"tuning")
c.save()

