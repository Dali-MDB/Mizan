"""Writes requests.json and expected.json: 15 questions on 2020-2023 texts (12 Arabic, 3 French controls).
Each answer comes from the French edition; texts lists the French text and its Arabic counterpart (same id in
both Arabic collections)."""
import json
from pathlib import Path

Q = [  # id, language, question, French text, Arabic text, article, answer
 ("o01", "ar", "ما هو الحد الأقصى لمجموع التخفيضات الجزئية المتتالية من العقوبة في مرسوم العفو الرئاسي الصادر في أفريل 2020، ومن هم المستثنون من هذا الحد؟",
  "JO-FR-2020-019-T02", "JO-AR-2020-019-T03", "8", "Moitié (1/2) de la peine pour les condamnés en matière délictuelle, sauf détenus primaires, détenus de plus de 60 ans, femmes et mineurs (D.P. 20-80, art. 8)."),
 ("o02", "ar", "ما هي ساعات الحجر الجزئي المنزلي المطبقة على ولاية الجزائر وفق المرسوم التنفيذي رقم 20-131؟",
  "JO-FR-2020-031-T04", "JO-AR-2020-031-T04", "4", "De 17 heures au lendemain 7 heures (D.E. 20-131, art. 4)."),
 ("o03", "ar", "ما هي الهياكل المؤهلة للحصول على علامة \"حاضنة\" في الجزائر؟",
  "JO-FR-2020-055-T05", "JO-AR-2020-055-T05", "21", "Toute structure publique, privée ou en partenariat public-privé qui appuie start-up et porteurs de projets innovants : hébergement, formation, conseil, financement (D.E. 20-254, art. 21)."),
 ("o04", "ar", "ما هي نسبة تعويض نفقات الحملة الانتخابية للمترشح للانتخابات الرئاسية الذي تحصل على أكثر من 20% من الأصوات المعبر عنها؟",
  "JO-FR-2021-017-T02", "JO-AR-2021-017-T01", "93", "30 % des dépenses réellement effectuées, dans la limite du plafond ; après résultats définitifs et validation des comptes (Ord. 21-01, art. 93)."),
 ("o05", "ar", "من هم الأشخاص غير القابلين للانتخاب لعضوية المجلس الشعبي الوطني في دائرة اختصاص عملهم، ولأي مدة بعد توقفهم عن العمل؟",
  "JO-FR-2021-017-T02", "JO-AR-2021-017-T01", "199", "Pendant leurs fonctions et 1 an après : ambassadeur, consul, wali, secrétaire général de wilaya, chef de daïra, magistrat, membre de l'ANP, etc. (Ord. 21-01, art. 199)."),
 ("o06", "fr", "Dans quel délai l'ARH procède-t-elle à l'examen préliminaire d'une demande d'extension d'une concession de transport par canalisation des hydrocarbures ?",
  "JO-FR-2021-042-T02", "JO-AR-2021-042-T02", "15", "Trois (3) jours ouvrables à compter du dépôt ; accusé de réception si le dossier est complet (D.E. 21-228, art. 15)."),
 ("o07", "ar", "في حالة رفض منح علامة الجودة لدار نشر أو مكتبة، أمام من يقدم الطعن وفي أي أجل؟",
  "JO-FR-2021-049-T03", "JO-AR-2021-049-T03", "14", "Recours auprès du ministère chargé de la culture, sur papier ou en ligne, dans 5 jours à compter de la notification du refus (D.E. 21-263, art. 14)."),
 ("o08", "ar", "ممّ تتكون الأمانة التقنية للجنة الانتخابية الوطنية المكلفة بانتخاب أساتذة القانون الدستوري أعضاء المحكمة الدستورية؟",
  "JO-FR-2021-060-T01", "JO-AR-2021-060-T01", "5", "Cinq fonctionnaires désignés par le président de la conférence nationale des universités et un greffier désigné par le Premier Président de la Cour suprême (D.P. 21-304, art. 5)."),
 ("o09", "ar", "في أي حالات تسحب صفة العضو في الجمعية العامة للغرفة الجزائرية للتجارة والصناعة؟",
  "JO-FR-2022-015-T02", "JO-AR-2022-015-T02", "51", "Démission, santé, privation des droits civils, inscription au fichier des fraudeurs, révocation, tout autre empêchement légal (D.E. 22-83, art. 51)."),
 ("o10", "ar", "بأي صفة يُدمج الأساتذة المتعاقدون العاملون في المؤسسات العمومية للتربية والتعليم وفق المرسوم التنفيذي رقم 22-461، وكيف يتم ترسيمهم؟",
  "JO-FR-2022-087-T07", "JO-AR-2022-087-T07", "3", "Intégrés en qualité de stagiaires, confirmés selon le décret exécutif 08-315 (D.E. 22-461, art. 3)."),
 ("o11", "ar", "كل كم سنة يُسمح للمقيم باقتناء سيارة مستعملة لوضعها حيز السير في الجزائر؟",
  "JO-FR-2023-011-T01", "JO-AR-2023-011-T01", "3", "Une seule fois tous les trois ans, à compter de la déclaration de mise à la consommation (D.E. 23-74, art. 3)."),
 ("o12", "fr", "Quel quorum est exigé pour les réunions du conseil d'orientation du centre d'approvisionnement et de maintenance des équipements et moyens didactiques ?",
  "JO-FR-2023-015-T03", "JO-AR-2023-015-T03", "16", "Deux tiers des membres ; à défaut, nouvelle réunion valable dans les 8 jours quel que soit le nombre (D.E. 23-94, art. 16)."),
 ("o13", "ar", "ما هو النص الذي ألغاه المرسوم الرئاسي المتضمن إنشاء المحافظة السامية للرقمنة؟",
  "JO-FR-2023-059-T03", "JO-AR-2023-059-T02", "29", "Le décret présidentiel 19-317 créant l'agence nationale de développement numérique (D.P. 23-314, art. 29)."),
 ("o14", "ar", "في أي أجل يجب على المنظمات النقابية التمثيلية إرسال المسائل التي ترغب في معالجتها إلى الهيئة المستخدمة قبل الاجتماع الدوري؟",
  "JO-FR-2023-067-T05", "JO-AR-2023-067-T05", "12", "30 jours ouvrables avant la réunion ; convocations envoyées 15 jours ouvrables avant (D.E. 23-362, art. 12)."),
 ("o15", "fr", "Selon la loi de finances rectificative pour 2023, avant quelle date les importateurs d'huile brute de soja doivent-ils entamer la production ou s'approvisionner sur le marché national ?",
  "JO-FR-2023-070-T01", "JO-AR-2023-070-T01", "18", "Au plus tard le 31 décembre 2023 (loi 23-15, art. 18, modifiant l'art. 148 de la loi 21-16)."),
]
here = Path(__file__).parent
(here / "requests.json").write_text(json.dumps([{"id": i, "question": q} for i, _, q, *_ in Q], ensure_ascii=False, indent=1), encoding="utf-8")
(here / "expected.json").write_text(json.dumps({
    "_note": "Answer key for requests.json (2020-2023 issues, chosen to compare Arabic chunk collections). texts: French text and its Arabic counterpart; articles: the article the answer rests on; answer: from the French edition.",
    "tasks": {i: {"kind": "question", "language": lang, "refused": False, "texts": [fr, ar], "articles": [art], "answer": ans}
              for i, lang, _, fr, ar, art, ans in Q}}, ensure_ascii=False, indent=1), encoding="utf-8")
