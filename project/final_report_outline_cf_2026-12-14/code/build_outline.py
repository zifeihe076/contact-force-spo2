"""Author a paragraph-level English paper plan using frozen study artifacts."""
from pathlib import Path
import csv, json, html
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf';OUT.mkdir(parents=True,exist_ok=True)
NAME='Physics-guided contact-force correction for static SpO2 estimation - Zifei He - Detailed Outline'
FONT=Path('C:/Windows/Fonts')
for name,file in [('Arial','arial.ttf'),('Arial-Bold','arialbd.ttf'),('Arial-Italic','ariali.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONT/file)))
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyGuide',fontName='Arial',fontSize=10,leading=14,spaceAfter=8,textColor=colors.HexColor('#20252A')))
styles.add(ParagraphStyle(name='GuideHeading',fontName='Arial-Bold',fontSize=10.2,leading=14,spaceBefore=7,spaceAfter=4,textColor=colors.HexColor('#333333'),keepWithNext=True))
styles.add(ParagraphStyle(name='SectionTitle',fontName='Arial-Bold',fontSize=19,leading=24,spaceAfter=12,textColor=colors.HexColor('#B70032')))
styles.add(ParagraphStyle(name='SmallGuide',fontName='Arial',fontSize=8.6,leading=11.5,spaceAfter=6,textColor=colors.HexColor('#46505A')))
styles.add(ParagraphStyle(name='CaptionGuide',fontName='Arial',fontSize=9,leading=12,spaceBefore=5,spaceAfter=10))
styles.add(ParagraphStyle(name='TableGuide',fontName='Arial',fontSize=8.7,leading=11))
styles.add(ParagraphStyle(name='RefGuide',fontName='Arial',fontSize=8.8,leading=12,spaceAfter=6))
styles.add(ParagraphStyle(name='TitleGuide',fontName='Arial-Bold',fontSize=23,leading=28,spaceAfter=10))
styles.add(ParagraphStyle(name='SubGuide',fontName='Arial',fontSize=11,leading=15,spaceAfter=9))
W,H=A4; M=43; CW=W-2*M
story=[];md=[];paragraph_index=[];figure_index=[]
def P(text,style='BodyGuide'):
    story.append(Paragraph(text,styles[style]));md.append(text.replace('<b>','**').replace('</b>','**').replace('<i>','*').replace('</i>','*'))
def head(text):P(text,'SectionTitle');md.append('')
def guide(section,title,text):
    P(section+' | '+title,'GuideHeading');P(text)
    paragraph_index.append({'paragraph':section,'purpose':title,'instruction':text})
def page(title):
    if story:story.append(PageBreak())
    md.extend(['','---','']);head(title)
def table(headers,rows,widths=None):
    if widths is None:widths=[CW/len(headers)]*len(headers)
    cell=lambda x:Paragraph(html.escape(str(x)),styles['TableGuide'])
    t=Table([[cell(x) for x in headers]]+[[cell(x) for x in row] for row in rows],colWidths=widths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#EDF1F4')),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#7D8993')),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#A8B1B8')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    story.extend([t,Spacer(1,9)])
    md.append('| '+' | '.join(headers)+' |');md.append('| '+' | '.join(['---']*len(headers))+' |')
    md.extend('| '+' | '.join(str(x) for x in row)+' |' for row in rows)
def art(path,maxh=260,maxw=None):
    path=ROOT/path; iw,ih=PILImage.open(path).size
    scale=min((maxw or CW)/iw,maxh/ih)
    im=Image(str(path),width=iw*scale,height=ih*scale);im.hAlign='CENTER';story.append(im)
def equation(key,maxw=400,maxh=45):
    art(Path('assets/equations')/(key+'.png'),maxh,maxw);story.append(Spacer(1,7))
def fig(number,path,caption,maxh=255,maxw=None):
    art(path,maxh,maxw);P('<b>Figure '+str(number)+'.</b> '+caption,'CaptionGuide')
    md.append('![Figure '+str(number)+']('+str(path).replace('\\','/')+')')
    figure_index.append({'number':number,'path':str(path),'caption':caption})
def read(name):
    with (ROOT/'tables'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

# PAGE 1: paper front matter and opening argument.
P('Physics-guided contact-force correction for static SpO<sub>2</sub> estimation','TitleGuide')
P('Zifei He<br/>Department of Electrical and Computer Engineering, Rutgers University','SubGuide')
P('<b>Detailed paper outline and figure bank</b> | Frozen CF-controlled study | 14 December 2026','SmallGuide')
P('This is an expanded writing guide, rather than the six-page final manuscript. Each numbered paragraph specifies its purpose, evidence and intended interpretation. The study concerns static measurements with highly stable controlled contact force. All figures and numerical tables refer to the adopted model and its declared controls.','BodyGuide')
table(['Final manuscript page','Recommended content'],[
('1','Abstract, Introduction and start of Related Work'),
('2','Related Work, physical derivation and preprocessing'),
('3','Model, training, output checks and Experimental Setup'),
('4','Accuracy and ablation results'),
('5','Participant and force diagnostics, failure injection'),
('6','Discussion, Conclusion and compact reproducibility appendix')],[100,CW-100])
P('References follow the six-page body. Combine related result panels when preparing the final layout. The full CDF and detailed tables below can serve as supplementary figure-bank material.','SmallGuide')
guide('Abstract, P1','One question, one method, one bounded conclusion',
      'Write one compact paragraph of about 130-160 words. Introduce contact-force interference in reflective pulse oximetry, then describe a small network that corrects the optical ratio R before a monotonic saturation mapping. State nine participants, 1,620 windows and leave-one-subject-out evaluation. Report MAE 0.4229 pp, reductions of 17.6% versus matched no-force and 13.7% versus force-only MLP, and the RMSE trade-off. End with the static, stable-contact scope.')
guide('1 Introduction, P1','Explain the measurement problem',
      'Introduce reflective red/infrared PPG and the AC/DC ratio of ratios used to estimate peripheral oxygen saturation. Explain that sensor pressure changes the optical and vascular measurement conditions, so the same physiological saturation can produce a different ratio. Define SpO2 and percentage-point error on first use. Use foundational pulse-oximetry and reflectance reviews [1-3], keeping the opening accessible to readers outside biomedical sensing.')
guide('1 Introduction, P2','State the research question',
      'Ask whether measured contact force can improve held-out-subject SpO2 estimation when force is introduced only through an explicit R-correction stage. Define the setting as static acquisition with highly stable force, rather than unrestricted daily wear. Explain why this setting helps examine measurement interference while limiting motion. Keep the question about predictive compensation, without claiming that a physiological causal effect has been identified.')
guide('1 Introduction, P3','State the contributions',
      'Close the section with three concrete contributions: an explicit force-to-R correction pathway with 339 parameters, controlled participant-separated comparisons against optical methods and diagnostic controls, and a verified release/defer policy tested by missing-force injection. Distinguish the previously completed collection and force-impact study from the present model evaluation. Summarize the main MAE improvement while reserving the full numerical comparisons for Results.')

# PAGE 2.
page('2 Related Work and physical motivation')
guide('2 Related Work, P1','Contact force and optical measurement',
      'Group the contact-force literature by what it establishes: changes to pulsatile amplitude and baseline [5-8], regulated-contact instrumentation [9], and wearable oximeter non-idealities [10,11]. Explain that force and pressure are related but have different units and depend on contact area. These studies motivate recording mechanical contact, but do not by themselves prove that the present correction is physiologically identified.')
guide('2 Related Work, P2','Existing optical estimators and prior experiments',
      'Summarize AC/DC SVR [13], spectral/RMS learning [14], engineered-feature GPR [15] and compact neural PPG estimators [16], with learned optical estimation [19] as broader context. Introduce the previously published controlled-force study [12] as evidence motivating this project. Call all benchmark implementations adaptations to this dataset. Make clear that reported source-paper scores are not mixed with the present LOSO results.')
guide('2 Related Work, P3','Position the physical knowledge',
      'Relate the design to theory-guided learning [17]: force changes an intermediate optical quantity before the saturation mapping. Explain how this differs from differential-equation PINNs [18], since the current loss does not solve a governing PDE. State the intended advantage as an interpretable computational pathway. The selected controls do not independently establish an accuracy contribution from each physical design choice.')
guide('3.1 Method, P1','Derive the small-pulse optical relationship',
      'Define B_lambda(F) as the force-dependent optical background, mu_lambda as an effective attenuation coefficient and Delta L_lambda(F) as pulsatile path-length modulation. Under a small-pulse approximation, expand the two pulse extrema around the same background. Explain the wavelength index and the opposite signs in the exponent. Cite the optical-law limitations [4] and contact-force evidence [5-8], rather than treating the simplified model as an exact tissue description.')
equation('optical_background',maxh=32)
equation('optical_acdc',maxh=27)
guide('3.1 Method, P2','Show why a ratio may still depend on force',
      'Divide AC by DC at each wavelength, then take the red/infrared ratio. The common background cancels to first order, but wavelength-dependent pulsatile path changes remain. Explain that force can therefore perturb R even at fixed saturation. This motivates correcting R with measured force. Do not infer the direction or size of the correction from this expression alone, and do not equate the learned corrected ratio with a measured force-free physiological target.')
equation('optical_ratio',maxh=41)
P('<b>Notation:</b> lambda is red or IR, F is force in N, AC is pulse amplitude, DC is baseline intensity, R is the measured ratio, Rc is the learned corrected ratio, and S-hat is predicted SpO2 in percent. Theoretical DC and AC are approximations to the implemented finite-window estimators.','SmallGuide')

# PAGE 3.
page('3 Method: complete prediction pathway')
fig(1,Path('assets/model_pipeline.png'),
    'Adopted prediction system. Red/IR PPG yields R, and segment force enters only the correction MLP. The raw-R shortcut is retained. Input/model checks and a finite-output check determine release or deferral. There is no output residual branch. This figure is the method reference for Sections 3.2-3.5.',maxh=430)
guide('3.2 Method, P1','Describe exactly the frozen preprocessing',
      'Describe each five-second, 1,250-sample window at 250 Hz. Apply fourth-order 0.5-5 Hz Butterworth zero-phase filtering within each window for AC extraction. Detect peaks and valleys with a minimum separation of about 0.25 s for each type. AC is mean peak minus mean valley, with a peak-to-peak fallback. DC is the unfiltered channel mean. The current results retain every original window. Do not substitute later signal-processing experiments into this description.')
guide('3.2 Method, P2','Define R and the force input',
      'Define q_lambda = AC_lambda/(abs(DC_lambda) + epsilon) and R = q_red/(q_IR + epsilon), using epsilon = 1e-8 to avoid division by zero. State that F is the exported segment-level contact force in N. Only R and F affect prediction despite the legacy five-column feature interface. The exported scalar force does not provide within-window force variability statistics.')

# PAGE 4.
page('3 Method: parameterization, loss and checks')
guide('3.3 Method, P1','Specify the learned correction',
      'Standardize only the correction inputs using training-partition statistics. A 2-16-16-1 MLP with two ReLU hidden layers outputs Delta R, which is added to unnormalized R. Give the 339-parameter total, including the saturation mapping. Explicitly distinguish the raw-ratio shortcut from an output residual. No subject ID, reference saturation or force signal enters any other predictive branch.')
equation('normalize',maxh=34)
equation('corrected_ratio',maxw=180,maxh=22)
guide('3.3 Method, P2','Define the saturation mapping and its limitations',
      'Give S-hat = 90 + 10 sigmoid[-(a Rc + b)], with a = softplus(a_raw) + 1e-6 and learned b. This maps finite corrected ratios into 90-100% and decreases with Rc. Explain that it need not decrease with the original R because the correction also depends on R. The bounded range reflects this study protocol and cannot support hypoxic estimation outside the range.')
equation('calibration',maxh=32)
guide('3.4 Method, P1','Explain the objective without overstating the penalty',
      'Describe participant-balanced SmoothL1 regression, with weights normalized across training samples. Add the optional penalty on the change in Rc when measured force is replaced by training-mean reference force. Define s_R as the training-derived ratio scale and eta as the penalty weight. This is a soft shrinkage penalty, not an exact anchoring constraint. Eight selected outer folds use eta = 0, so the observed gain cannot be attributed solely to this penalty.')
equation('loss_data',maxh=30)
equation('loss_force',maxh=40)
equation('loss_total',maxh=23)
guide('3.5 Method, P1','Specify evidence required before release',
      'Describe two checks: source/input integrity and force support, followed by model/policy identity and consistency of the dataset, split and normalization. Release requires both checks and a finite prediction in the allowed range. Any failed check defers output. An authenticated-cache repair may restore original evidence and rerun all checks. Reference labels never decide whether an estimate is released. Separate these software checks from predictive accuracy.')

# PAGE 5.
page('4 Experimental Setup')
guide('4.1 Setup, P1','Describe the controlled dataset',
      'Introduce the precision force-control apparatus, wrist reflective red/IR sensor and finger reference oximeter in Figure 2. Report nine participants, 15 nominal force levels from 0.2 to 3.0 N, and 1,620 five-second windows. Each force level contributes 108 windows across the nine participants. Reference saturation is predominantly 95-97%. Treat highly stable force as an acquisition-protocol description unless raw within-window force variability is separately quantified.')
fig(2,Path('assets/acquisition_photo.png'),
    'Self-collected acquisition apparatus. The vertical actuator regulates wrist-sensor contact while a finger oximeter provides the reference saturation. Photograph extracted from the existing study illustration.',maxh=175)
guide('4.2 Setup, P1','Define two comparison families',
      'First compare accuracy with five optical-only adaptations: AC/DC SVR [13], FFT/RMS kNN [14], engineered-feature GPR [15], DCT and FCN [16]. Disclose their common 90-100% evaluation clipping. Then compare matched no-force, force-only MLP and training-mean/median constants. No-force replaces measured force with the training mean while retaining the architecture. The standalone force-only network has no correction or physical branch. Describe each adaptation and its search grid in the appendix.')
guide('4.3 Setup, P1','Explain participant separation and model selection',
      'Use nine outer leave-one-subject-out folds and three participant-disjoint inner groups. All normalization, label initialization, feature selection and tuning use training data only. For the adopted model, seed 2026 selects four candidates from SmoothL1 transitions {0.1, 0.5} and penalty weights {0, 0.1}. Seeds 2027 and 2028 reuse the selected settings and refit duration. All models use identical retained windows and outer test participants, with declared differences between their objectives and candidate grids.')
guide('4.3 Setup, P2','State small-sample training controls',
      'Report AdamW, learning rate 0.003, weight decay 0.001, gradient clipping at 5, a 240-epoch cap and patience 25 for the adopted model. One update per epoch is used for the first 30 epochs, then two. Participant-balanced loss, small capacity, inner validation and early stopping limit overfitting. Explain that these controls reduce risk rather than establish population generalization, and acknowledge the preceding exploratory model selection.')
guide('4.4 Setup, P1','Define endpoints and the failure protocol',
      'Compute MAE and RMSE for each participant and seed, average seed metrics within participant, then average participants equally. Use percentage points throughout. Report paired participant-bootstrap intervals as exploratory. For failure injection, replay every held-out window under clean and missing-force conditions, with a separate authenticated-cache repair test. Each condition contains 1,620 windows times three seeds, or 4,860 replay attempts, not independent acquisitions.')

# PAGE 6.
page('5.1 Results: accuracy against optical methods')
guide('5.1 Results, P1','Report the main accuracy comparison',
      'Open with Figure 3 and Table 1. State that the adopted model achieves MAE 0.4229 pp, compared with 0.4963-0.5236 pp for the five selected optical adaptations. Name the strongest optical MAE control, AC/DC SVR, and report its 14.8% relative MAE reduction. Attribute these numbers to the current shared-dataset LOSO study, rather than the original publications. Avoid a general state-of-the-art claim.')
fig(3,Path('figures/comparisons/cf_accuracy.png'),
    'Accuracy comparison on all 1,620 held-out windows. Metric colors are fixed: blue for MAE and orange for RMSE. Black outlines mark the proposed model. These are dataset-specific published-method adaptations, with lower values preferred.',maxh=250)
acc=read('accuracy.csv')
table(['Table 1. Method','MAE (pp)','RMSE (pp)'],[(r['label'],f"{float(r['MAE']):.4f}",f"{float(r['RMSE']):.4f}") for r in acc],[CW-150,75,75])
guide('5.1 Results, P2','Retain the competing RMSE result',
      'Immediately report RMSE 0.6005 pp, which is higher than the 0.5395-0.5965 pp range of these optical adaptations. Explain that better average absolute error coexists with relatively larger squared-error contributions. Relate this to the MAE-oriented training and error-distribution diagnostics without claiming that training choice alone has been proven to cause the trade-off. Conclude that the measured advantage concerns MAE, not uniform superiority across error metrics.')

# PAGE 7.
page('5.2 Results: contribution controls')
guide('5.2 Results, P1','Isolate the value of measured force',
      'Use Figure 4 and Table 2 to compare the adopted model with matched no-force. Report MAE 0.4229 versus 0.5134 pp, a 17.6% reduction, and RMSE 0.6005 versus 0.6217 pp. The paired MAE gain is 0.0904 pp with exploratory 95% interval [0.0663, 0.1078]. This is the strongest architecture-matched evidence for the contribution of measured force. The ablation does not remove or separately test every physical design component.')
fig(4,Path('figures/comparisons/cf_ablation.png'),
    'Contribution controls and auxiliary constants, using identical outer test windows. The matched no-force control retains the correction architecture. Force-only MLP predicts from force alone. Constants use training labels only. Blue and orange denote MAE and RMSE.',maxh=230)
ab=read('controls.csv')
table(['Table 2. Control','MAE (pp)','RMSE (pp)'],[(r['label'],f"{float(r['MAE']):.4f}",f"{float(r['RMSE']):.4f}") for r in ab],[CW-150,75,75])
guide('5.2 Results, P2','Show the joint optical-and-force contribution',
      'Compare against the standalone force-only MLP: MAE decreases from 0.4901 to 0.4229 pp, or 13.7%, with paired gain 0.0672 pp and exploratory interval [0.0572, 0.0745]. All nine participants improve MAE in both principal control comparisons. However, force-only RMSE is lower, at 0.5301 pp. Use the constants to contextualize the narrow label range. These comparisons support information from both R and force, while leaving the independent benefit of the physical parameterization unestablished.')
P('Uncertainty unit: participants after averaging three seed-specific metrics. Nine participants and repeated prior exploration limit inferential strength. The force-only control is not capacity- or objective-matched to the adopted model.','SmallGuide')

# PAGE 8.
page('5.3 Results: participant and distribution checks')
guide('5.3 Results, P1','Check whether the average hides participant failures',
      'Describe Figure 5 before introducing additional statistics. Explain that every participant has lower MAE with measured force than with matched no-force after seed averaging, but RMSE improvements are less uniform. The result addresses cross-participant consistency within this small cohort. Do not count seed repetitions as additional participants, and do not treat the nine-fold result as validation in a new external population.')
fig(5,Path('figures/diagnostics/cf_person_errors.png'),
    'Per-participant error of the adopted model (Full) and matched no-force control. Each bar averages three separately scored seeds. Full here denotes the current correction-only model. Shared y-axis units are SpO2 percentage points.',maxh=188)
guide('5.3 Results, P2','Explain the lower-MAE and heavier-tail combination',
      'Use Figure 6 to show where the absolute-error distributions differ. The adopted model places more mass at low errors over much of the distribution, while its extreme tail is not uniformly improved. Explain why MAE and RMSE can rank methods differently. The CDF weights each participant-seed partition equally, and its unit remains the window-level absolute error. It is a distribution diagnostic rather than a new independent test.')
fig(6,Path('figures/diagnostics/cf_error_cdf.png'),
    'Equal-participant, equal-seed empirical CDF of absolute error. No test rows are trimmed, filtered or clipped for this plot. Curves are generated from the frozen predictions, rather than ensemble-averaged predictions.',maxh=215)
P('Final-layout option: combine the participant and force panels in the body. Move the full CDF to an allowed appendix if space is limited, while retaining RMSE in the main comparison table.','SmallGuide')

# PAGE 9.
page('5.4 Results: dependence on contact force')
guide('5.4 Results, P1','Localize the measured-force gains',
      'Describe Figure 7 using all 15 original force levels, with identical support for both models. The adopted model has lower MAE at 10 of 15 levels. Improvements are especially visible at 2.0-2.4 N, but are not uniform, including a reversal at 1.8 N. State that these are conditional prediction errors, not an estimate of a causal physiological response at fixed saturation. All bins include nine participants and 108 distinct windows.')
fig(7,Path('figures/diagnostics/cf_force_errors.png'),
    'Current-model MAE and signed bias by force. Bias equals prediction minus reference. Metrics are computed within participant and seed, averaged over seeds, then equally over participants at each level. All 15 force levels are shown without smoothing or bin deletion.',maxh=260)
table(['Table 3. Selected level','Proposed MAE','No-force MAE','Proposed bias','No-force bias'],[
('0.2 N','0.0626','0.2572','-0.0492','-0.2508'),
('1.8 N','0.4940','0.3996','-0.4940','-0.3981'),
('2.0 N','0.2787','0.5991','-0.0070','+0.4403'),
('2.2 N','0.1894','0.5323','-0.1581','+0.4234'),
('2.4 N','0.2053','0.5860','-0.1152','+0.4642'),
('3.0 N','0.8357','0.8736','+0.7297','+0.4710')],[105,101,101,101,CW-408])
guide('5.4 Results, P2','Separate average compensation from global drift suppression',
      'Use the signed-bias panel to qualify the compensation claim. The span across force-level mean biases is about 1.2237 pp for the adopted model and 0.8837 pp for matched no-force. Thus the current model improves overall MAE but does not demonstrate uniform bias suppression across force. Discuss the large remaining error at 3.0 N and the 1.8 N reversal as concrete limitations. Avoid importing force-drift values from a different model.')
P('Table 3 highlights both improvements and reversals. Figure 7 includes every force level, and the accompanying CSV contains the full support counts and metrics. All tabulated errors are percentage points.','SmallGuide')

# PAGE 10.
page('5.5 Results: verified output and failure injection')
guide('5.5 Results, P1','Show the decision and the evidence it requires',
      'Walk through one release decision using Figure 1: valid R and force, verified source and model identity, then a finite allowed-range prediction. Present clean versus missing-force replay in Figure 8. In gate-only mode, all 4,860 clean attempts release and all 4,860 missing-force attempts defer. A missing input is not silently replaced with an unverified value. Make the denominator and the distinction between scientific accuracy and software behavior explicit.')
fig(8,Path('figures/gate/cf_gate_decisions.png'),
    'Failure-injection replay. Missing force causes deferral unless authenticated original evidence is restored and all checks pass. A model-hash mismatch remains deferred with repair enabled. Each condition replays the same 1,620 held-out windows across three seeds.',maxh=275)
table(['Table 4. Condition / policy','Released','Deferred'],[
('Clean / gate only','4,860','0'),
('Missing force / gate only','0','4,860'),
('Missing force / verified cache repair','4,860','0'),
('Model hash mismatch / repair enabled','0','4,860')],[CW-150,75,75])
guide('5.5 Results, P2','Explain what repair establishes',
      'Describe authenticated-cache restoration as recovery of known original input evidence, followed by fresh verification. It does not infer truly unmeasured force and does not validate physiological correctness. Mention that further scripted faults are archived, but keep one compact missing-force result central to the paper. A persistent model mismatch remains deferred even in repair-enabled mode. Conclude only that the implemented checks behave as specified on these injected cases.')

# PAGE 11.
page('6 Discussion, 7 Conclusion and Appendix A')
guide('6 Discussion, P1','Answer the research question at the supported level',
      'Interpret the matched no-force comparison as evidence that measured force can improve this explicit correction-based estimator under static, highly stable contact. The force-only comparison indicates useful optical information beyond the mechanical variable. Explain that the architecture makes the computational location of force clear. Its learned Rc has no independent physiological reference, so computational interpretability is stronger than physiological or causal identification.')
guide('6 Discussion, P2','Explain the error trade-offs and data limits',
      'Discuss the narrow 95-97% saturation range, small cohort and strong constant baselines. Include the higher RMSE than several controls and the nonuniform force-bin response, rather than relying solely on the aggregate MAE reduction. The exported participants have matching force-label profiles despite reported independent acquisition, so force-related label structure remains a possible confound. Distinguish this limitation from a claim that the labels were duplicated.')
guide('6 Discussion, P3','State the next discriminating experiment',
      'Propose a larger controlled dataset that crosses force conditions with independently varying saturation, repeats force levels over time, and records raw force variability and reference timing. Explain that this would separate contact-induced optical distortion from force-correlated label patterns. A prospectively frozen external test would reduce the optimism from repeated method exploration. Improving tail errors and validating the corrected ratio require additional evidence beyond the current MAE results.')
guide('7 Conclusion, P1','Conclude with one quantitative finding and one limit',
      'Use three or four sentences. Restate that force acts only through R correction, report MAE 0.4229 pp and the 17.6% reduction relative to matched no-force, then note consistent participant-level MAE gains. End with the static, stable-contact and narrow-saturation scope. Do not claim clinical accuracy, all-metric superiority, universal force-drift suppression, or independent proof that the physical parameterization is responsible for the accuracy gain.')
guide('Appendix A, P1','Identify the exact reproducible experiment',
      'Name the source revision, environment lockfile, dataset and prepared-feature hashes, saved subject assignments, selected parameters, all 27 main checkpoints and their matched no-force counterparts. Explain the aggregation order and deterministic checkpoint replay. Provide commands for preprocessing, training, evaluation and plotting through the final repository. Reference the frozen study and figure-source paths in the accompanying evidence map. This outline does not certify that the final repository package has been assembled.')
guide('Appendix A, P2','Report verified runs and course artifacts',
      'Describe smoke and full CPU configurations, executable tests, compute.json, receipt.json and deterministic trace/replay records. Report runtime and peak memory only after measuring the final adopted-model submission path. Link the repository at https://github.com/zifeihe076/contact-force-spo2 and identify the eventual commit or release containing this model. Do not substitute timing, test totals or checkpoint counts from a different historical submission. Distinguish frozen scientific measurements from remaining submission packaging work.')
P('<b>Known verification:</b> the current correction/no-force prediction file covers 9,720 rows, with 1,620 rows per model and seed. The independent historical reproduction audit reports zero maximum prediction difference. Newly generated result figures retain all rows and preserve the frozen model settings.','SmallGuide')

# PAGE 12.
page('References for the planned manuscript')
P('Use numbered citations in order of appearance when drafting the final paper. The numbering below is a writing-guide map. All entries are published articles or proceedings. Cite the published force-impact paper rather than the thesis. No DOI strings are required.','SmallGuide')
refs=[
'J. Allen. Photoplethysmography and its application in clinical physiological measurement. Physiological Measurement, 28(3):R1-R39, 2007.',
'M. Nitzan, A. Romem and R. Koppel. Pulse oximetry: fundamentals and technology update. Medical Devices: Evidence and Research, 7:231-239, 2014.',
'H. Lee, H. Ko and J. Lee. Reflectance pulse oximetry: Practical issues and limitations. ICT Express, 2(4):195-198, 2016.',
'I. Oshina and J. Spigulis. Beer-Lambert law for optical tissue diagnostics: current state of the art and the main limitations. Journal of Biomedical Optics, 26(10):100901, 2021.',
'X. F. Teng and Y. T. Zhang. The effect of contacting force on photoplethysmographic signals. Physiological Measurement, 25(5):1323-1335, 2004.',
'J.-P. Sirkia, T. Panula and M. Kaisti. Investigating the impact of contact pressure on photoplethysmograms. Biomedical Engineering Advances, 7:100123, 2024.',
'J. M. May et al. Effects of contact pressure in reflectance photoplethysmography in an in vitro tissue-vessel phantom. Sensors, 21(24):8421, 2021.',
'J. Lambert Cause et al. The impact of contact force on signal quality indices in photoplethysmography measurements. Applied Sciences, 14(13):5704, 2024.',
'J. K. Sim, B. Ahn and I. Doh. A contact-force regulated photoplethysmography (PPG) platform. AIP Advances, 8(4):045210, 2018.',
'D. Berwal et al. SpO2 measurement: Non-idealities and ways to improve estimation accuracy in wearable pulse oximeters. IEEE Sensors Journal, 22(12):11653-11664, 2022.',
'P. H. Charlton et al. The 2023 wearable photoplethysmography roadmap. Physiological Measurement, 44(11):111001, 2023.',
'Z. He, Z. Cai, J. Sun, J. Li, C. Liu and C. Yang. A Preliminary Quantitative Analysis of Contact Force Effects on Peripheral Oxygen Saturation Prediction from Reflectance Photoplethysmography. IEEE Sensors Journal, early access, 2026.',
'M. Ogawa et al. Attempt of a novel calibration method of pulse oximetry using support vector machines regression. Proceedings of IEEE EMBC, pp. 1485-1488, 2009.',
'I. Badiola Aguirregomezcorta et al. Learning about reflective PPG for SpO2 determination using Machine Learning. Current Directions in Biomedical Engineering, 7(2):33-36, 2021.',
'M. N. I. Shuzan et al. Machine Learning-Based Respiration Rate and Blood Oxygen Saturation Estimation Using Photoplethysmogram Signals. Bioengineering, 10(2):167, 2023.',
'T. Samavati, M. Farvardin and A. Ghaffari. Parameter-Efficient Deep Learning Models for Vital Sign Estimation From PPG. Healthcare Technology Letters, 13:e70083, 2026.',
'A. Karpatne et al. Theory-Guided Data Science: A New Paradigm for Scientific Discovery from Data. IEEE Transactions on Knowledge and Data Engineering, 29(10):2318-2331, 2017.',
'M. Raissi, P. Perdikaris and G. E. Karniadakis. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378:686-707, 2019.',
'Y. Zhong et al. Enhanced SpO2 estimation using explainable machine learning and neck photoplethysmography. Artificial Intelligence in Medicine, 145:102685, 2023.'
]
for i,r in enumerate(refs,1):P('['+str(i)+'] '+r,'RefGuide')

# PAGE 13.
page('Figure and evidence map')
P('The result figures are generated from saved measurements. No model is refitted for this outline. The eight figures comprise a method diagram, an acquisition photograph, and six result figures. Source paths below are relative to the project directory.','BodyGuide')
table(['Figure / evidence','Frozen source'],[
('1. Prediction pathway','poster_main_physics_2026-12-13/.build/final_method.png'),
('2. Acquisition photograph','Original acquisition illustration embedded in the final poster PPTX, photograph panel only'),
('3. Optical comparison','poster_main_physics_2026-12-13/tables/accuracy_comparison.csv'),
('4. Contribution controls','poster_main_physics_2026-12-13/tables/ablation_comparison.csv; force_core_optimization_2026-12-07/all_comparison/macro_metrics.csv (constants only)'),
('5-7. Participant, CDF and force diagnostics','cf_physics_only_reproduction_2026-12-13/mae_aligned/test_predictions.csv'),
('8. Release/defer decisions','cf_main_model_2026-12-13/gate/task_metrics.csv'),
('Paired exploratory intervals','cf_main_model_2026-12-13/tables/paired_comparisons.csv (current correction model and declared controls only)'),
('Training configuration and checkpoints','cf_physics_only_reproduction_2026-12-13/mae_aligned/selected_params.csv and models/cf/'),
('Scientific comparison audit','cf_physics_only_reproduction_2026-12-13/comparison/summary.json')],[143,CW-143])
P('Writing and layout checklist','GuideHeading')
P('Keep Introduction and Related Work separate. Use the same model definition, units and aggregation order throughout. Retain MAE and RMSE side by side, label literature methods as adaptations, and state participant-level uncertainty. Define every symbol once. Reserve force only for R correction. Align every conclusion with the current figure, rather than a historical result. Output checks establish evidence integrity on scripted tests, not physiological accuracy.','BodyGuide')
P('Files accompanying this outline','GuideHeading')
P('The editable Markdown mirrors the paragraph guidance. PNG and vector PDF plots are saved in figures/, while tables/ contains the copied comparison values. Diagnostic CSVs accompany their plots. assets/ contains the existing diagram, extracted photograph and equation artwork. source_sha256.json records the original inputs, and provenance.json records the Chrome-generated plotting code. Model settings, raw data, weights and archived experiment outputs are unchanged.','BodyGuide')
P('Final-paper figure placement','GuideHeading')
table(['Manuscript area','Recommended placement'],[
('Methods / setup','Acquisition inset (Figure 2) and prediction diagram (Figure 1)'),
('Main results','Accuracy (Figure 3) and contribution controls (Figure 4)'),
('Robustness diagnostics','Combine participant MAE (Figure 5) and force-dependent MAE/bias (Figure 7)'),
('Verification results','Missing-force release/defer panel from Figure 8'),
('Appendix if permitted','Full error CDF (Figure 6), detailed tables and command/configuration listings')],[143,CW-143])

def footer(c,doc):
    c.saveState();c.setStrokeColor(colors.HexColor('#CCD3D9'));c.line(M,36,W-M,36)
    c.setFont('Arial',8);c.setFillColor(colors.HexColor('#59646E'))
    c.drawString(M,24,'CF-controlled study | Paragraph-level paper outline | Zifei He')
    c.drawRightString(W-M,24,str(doc.page));c.restoreState()
pdf=OUT/(NAME+'.pdf')
doc=SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=M,leftMargin=M,topMargin=42,bottomMargin=47,title=NAME,author='Zifei He',subject='English paragraph-level conference paper plan with frozen CF-controlled results')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
(ROOT/(NAME+'.md')).write_text('\n\n'.join(md),encoding='utf-8')
(ROOT/'paragraph_and_figure_index.json').write_text(json.dumps({'paragraphs':paragraph_index,'figures':figure_index},indent=2),encoding='utf-8')
print(pdf)
print('Paragraph guides:',len(paragraph_index),'Figures:',len(figure_index))
