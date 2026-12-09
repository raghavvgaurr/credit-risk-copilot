# Credit Risk Copilot: hum kya bana rahe hain (simple Hinglish mein)

Ye file tere liye hai, taaki tu project ko andar se samjhe aur interview mein confidently bol sake.
Saare numbers asli hain, `reports/` folder se liye gaye hain.

---

## 1. Problem kya hai?

Bank ya NBFC ke paas roz hazaaron loan applications aati hain. Har ek pe decide karna hai: **loan de ya na de?**

Teen badi dikkatein hain:

1. **Jinki credit history nahi hai, wo pis jaate hain.** Students, pehli naukri wale, chhote shehron ke log. Bureau mein inka record nahi hota (isko *thin file* kehte hain), toh bank darr ke reject kar deta hai, chahe banda achha ho.
2. **Reject hone wale ko reason nahi milta.** "Sorry, not approved", bas. Customer ko pata hi nahi kya sudhare.
3. **Seedha "haan ya na".** Bank ye nahi bolta ki "₹5 lakh nahi, par ₹3.5 lakh de sakte hain". Achha customer haath se nikal jaata hai.

**Humara system teeno theek karta hai:** risk ka sahi number, uske reasons, aur reject ki jagah ek chhota loan offer (counter-offer). Upar se LLM in sab ko ek simple letter mein likhta hai, English ya Hindi mein.

---

## 2. Data kya hai?

**Home Credit Default Risk** (Kaggle). Home Credit ek asli company hai jo unbanked logon ko loan deti hai, toh ye data bilkul isi problem ka hai.

- **3,07,511 asli applicants**, 7 tables.
- Main table: income, loan amount, EMI, age, job, education waghera.
- Baaki 6 tables: doosre lenders ke loans (bureau), unki monthly history, Home Credit ke purane loans, har EMI time pe bhari ya late, POS loans, credit card ka use.
- **Target:** banda default karega ya nahi. **8.07%** log default karte hain, matlab data imbalanced hai.

---

## 3. Humne kya kiya, step by step

### Step 1: Feature engineering (raw data ko signals mein badalna)

Model raw tables nahi samajhta. Har applicant ki ek row banani padti hai, toh 7 tables ko mila ke **183 features** banaye. Kuch examples:

| Feature | Matlab | Kyun zaroori |
|---|---|---|
| CREDIT_TO_INCOME | loan, income ka kitna guna | bada loan + kam income = risk |
| ANNUITY_TO_INCOME | EMI, income ka kitna hissa | EMI bhaari toh default ka chance zyada |
| INST_LAST_YEAR_IS_LATE_MEAN | pichhle saal kitni EMI late | sabse seedha behaviour signal |
| CARD_UTILISATION_LAST_6M | card limit ka kitna use | limit full = paise ki tangi |
| PREV_REFUSED_LAST_YEAR | pichhle saal kitni baar reject hua | doosre lender bhi mana kar rahe |
| THIN_FILE | bureau mein koi record nahi | research question ke liye |

**Ek data bug bhi pakda:** DAYS_EMPLOYED mein 365243 likha tha (matlab 1000 saal ki naukri!). Ye asal mein "pensioner / naukri nahi" ka code tha. Usko missing (NaN) bana diya, taaki model is nakli number ko asli naukri na samjhe. LightGBM missing values ko khud handle kar leta hai.

**Thin-file ki definition data dekh ke badli:** "kahin bhi koi history nahi" wale sirf 0.8% the, itne kam logon pe kuch measure nahi ho sakta. Industry mein thin-file ka matlab hota hai "bureau mein record nahi". Aise **14.3%** log hain, aur inka default rate **10.1%** hai, baaki logon ka **7.7%**.

### Step 2: Model training

- **Holdout:** 20% data (61,503 log) pehle hi alag rakh diya. Model ne isko kabhi nahi dekha. Saare final numbers isi pe hain, isliye results imaandaar hain.
- **Baseline:** Logistic Regression, top 25 features pe. Banks ka purana "scorecard" style. Iske bina koi nahi bata sakta ki naya model kitna better hai.
- **Main model:** LightGBM, 5-fold cross-validation aur early stopping ke saath.
- **Monotone constraints:** model ko bola ki "loan/income badhe toh risk kam nahi ho sakta". Isse model ka logic business ke hisaab se rehta hai, aur regulator ko samjhana aasan hota hai.
- **Calibration:** isotonic regression. Iska kaam: model "10% risk" bole toh asal mein bhi ~10% log default karein. Bank ko ranking nahi, **sahi probability** chahiye, kyunki paisa usi se calculate hota hai.

### Step 3: Decision (sirf prediction nahi)

- **Threshold paise se chuna, accuracy se nahi.** Har cutoff pe profit nikala: achhe loan pe 12% kamaai, default pe 60% nuksaan. Jahan profit sabse zyada aaya, wo cutoff liya: **16.5%**. Ye holdout pe nahi, training ke out-of-fold predictions pe chuna, taaki cheating na ho.
- **3 decisions:**
  - Risk 16.5% se kam: **approve**.
  - 16.5% se 24.75% tak: **manual review**, insaan dekhega.
  - Usse upar: **reject**.
- **Risk band A-E:** officer ke liye jaldi samajhne wala grade.
- **Reasons:** LightGBM ke SHAP values se har applicant ke top 4 "risk badhane wale" aur "risk ghatane wale" factors, aam bhasha mein.
- **Counter-offer:** reject hone wale ke liye loan ko 95%, 90%, ... 30% tak chhota karke check karta hai ki kis amount pe model approve karega. Sabse bada approve hone wala amount offer kiya jaata hai.

### Step 4: LLM layer (GenAI part)

Groq pe `gpt-oss-120b` model applicant ke liye letter likhta hai, English ya Hindi mein. Asli mehnat **safety** mein hai:

1. LLM ko sirf **saaf kiye hue facts** milte hain. Na applicant ID, na exact probability, na gender, na family status, na "social circle mein defaults".
2. **Rule check:** letter mein koi aisa number hai jo facts mein nahi tha? Gender ka zikr? Galat decision likha? Agar haan, toh fail.
3. **LLM judge:** doosra LLM call check karta hai ki koi baat mann se toh nahi banayi.
4. Fail hua toh **ek baar retry**, galti batake. Phir bhi fail toh **fixed template letter**. Customer tak galat letter kabhi nahi jaata.

### Step 5: Backend aur monitoring

- **FastAPI:** `/applicants/{id}/score`, `/score` (naya applicant), `/applicants/{id}/letter?language=hi`, `/health`, `/model`. Frontend tum banaoge, ye sab ready hai.
- **Drift monitoring (PSI):** naye mahine ka data purane se kitna alag hai, ye check karta hai. Bahut alag ho toh alert deta hai ki model ko retrain karo.
- **35 tests** pass ho rahe hain.

---

## 4. Asli results (holdout, 61,503 log)

### Model kitna achha hai

| | Logistic Regression | LightGBM + calibration |
|---|---|---|
| AUC | 0.743 | **0.790** |
| Gini | 0.485 | **0.581** |
| KS | 0.360 | **0.436** |
| Calibration error (ECE) | - | **0.0022** |

- **AUC 0.790** ka matlab: ek defaulter aur ek achhe customer ko random uthao, toh 79% baar model defaulter ko zyada risky bolega. Home Credit pe ye solid number hai. Kaggle ke top log heavy ensembles se ~0.80 tak gaye the, aur hum ek single, samjhaane layak model se 0.79 pe hain.
- **ECE 0.0022:** predicted risk aur asli default rate mein average 0.2% ka farak. Matlab probabilities pe bharosa kiya ja sakta hai.

### Paisa (sabse important, bank yahi dekhta hai)

| Policy | Approval rate | Profit |
|---|---|---|
| Sabko approve karo | 100% | 2,413.6 M |
| Logistic Regression | 89.2% | 2,626.4 M |
| **LightGBM (humara)** | **86.6%** | **2,744.0 M** |

Sabko approve karne se **+330 M (+13.7%)** zyada profit, aur purane scorecard se **+117.6 M** zyada. (Assumptions: 12% margin, 60% loss. Ye `config.py` mein badle ja sakte hain.)

### Counter-offer

- Reject hone walon mein se **50.8%** ko chhota loan offer mila.
- Median offer: maange gaye amount ka **75%**.
- Jinko offer mila, unka asli default rate **19.7%** tha. Jinko nahi mila, unka **34.1%**. Matlab model sahi logon ko offer de raha hai.
- Imaandaari wali baat: ye 19.7% poore loan pe hai, chhote loan pe kya hota ye data mein nahi hai, toh ye upper bound hai.

### Research question: thin-file logon ke liye model kitna kaam karta hai?

| Feature set | Sab | Thin file | History wale |
|---|---|---|---|
| Sirf application | 0.717 | 0.707 | 0.717 |
| + external scores | 0.764 | 0.744 | 0.766 |
| + bureau + Home Credit behaviour (external scores nahi) | 0.763 | 0.752 | 0.764 |
| Sab kuch | 0.785 | 0.777 | 0.785 |

**Finding:** thin-file logon ke liye unka **Home Credit ke saath purana behaviour** (EMI time pe bhari ya nahi, card use) external credit scores se **zyada kaam ka** hai (0.752 vs 0.744). Matlab bureau history na ho tab bhi lender apne data se achha decision le sakta hai. Ye ek research-style insight hai, sirf "model banaya" wali baat nahi.

### Fairness check

Gender model ka input hi nahi hai, sirf check karne ke liye use kiya.

| Group | Default rate | Approval | Galat reject | Model AUC |
|---|---|---|---|---|
| Female | 7.0% | 88.7% | 9.0% | 0.786 |
| Male | 10.2% | 82.7% | 13.5% | 0.788 |
| Age < 30 | 11.3% | 77.0% | 18.8% | 0.767 |
| Thin file | 10.1% | 81.1% | 15.2% | 0.779 |
| History wale | 7.7% | 87.6% | 9.8% | 0.791 |

- Model har group mein lagbhag barabar achha rank karta hai (AUC 0.77-0.79).
- Approval mein farak zyaada-tar asli default rate ke farak se aata hai.
- **Par** young (<30) aur thin-file log zyada "galat reject" hote hain. Yahi woh group hai jiske liye counter-offer aur manual review bane hain. Ye baat report mein khul ke likhi hai, chhupayi nahi.

### LLM letters

- 24 letters test kiye: 3 decisions (approve / review / reject) × 2 bhashaayein × 4 log.
- **24/24 pass:** 21 pehli baar mein, 3 retry ke baad.
- Ek asli example (reject): letter mein 26 din ki late EMI aur 21.4% late payments jaise asli facts the, koi number mann se nahi banaya tha.

---

## 5. Kya limitations hain (interview mein khud bolna, impress hote hain)

1. **Selection bias / reject inference:** data mein sirf woh log hain jinko loan mila tha. Jinko pehle reject kiya gaya, unka outcome kabhi pata hi nahi chala.
2. **Time column nahi hai:** isliye "out-of-time" test nahi ho saka. Asli bank mein pichhle saal pe train karke is saal pe test karte.
3. **Profit assumptions:** 12% margin aur 60% loss maana hai, asli numbers bank dega.
4. **OCCUPATION_TYPE** model ke reasons mein aata hai. Legal hai, par customer ko bura lagta. Isliye letter mein occupation, employer type, education jaise "kaun ho" wale factors ek neutral line ban jaate hain ("general employment and income profile"), bina value ke. Model inhe use karta rehta hai, aur officer ko poora reason dikhta hai.

---

## 6. Interview mein kaise bolna hai (30 second pitch)

> "Maine Home Credit ke 3 lakh applicants pe ek credit decisioning system banaya, especially un logon ke liye jinki credit history nahi hai. LightGBM model holdout pe 0.79 AUC deta hai, logistic scorecard se 0.05 zyada, aur calibrated hai (ECE 0.002). Threshold accuracy se nahi, profit se chuna, jisse approve-all se 13.7% zyada profit aata hai. Har decision ke saath SHAP reasons aur reject ki jagah ek chhota loan offer milta hai, jo aadhe rejected logon ko mila. Ek LLM layer English aur Hindi mein letter likhti hai, faithfulness checks ke saath taaki koi baat hallucinate na ho. Research side pe maine dikhaya ki thin-file logon ke liye lender ka apna repayment data external credit scores se zyada useful hai."

**Agar poochhe "LLM kyun, sirf template kyun nahi?"** Template har customer ko same robotic letter deta hai, aur Hindi ya doosri bhasha mein scale nahi hota. LLM natural letter likhta hai, aur checks ensure karte hain ki wo sirf facts bole. Template backup ke liye rakha hai.

**Agar poochhe "AUC 0.80 kyun nahi?"** Kaggle winners ne sau models ka ensemble banaya tha. Bank mein ek model chahiye jo samjhaaya ja sake, calibrated ho aur monitor ho sake. Maine 0.01 AUC ke badle explainability aur reliability chuni.

---

## 7. Aage kya

- [x] Streamlit testing page: `streamlit run app/streamlit_app.py`
- [x] GitHub pe public push
- [ ] Asli frontend (API ready hai).
- [ ] Loan officer ke liye RAG copilot: "is applicant jaise pichhle 10 cases dikhao".
- [ ] Hindi template fallback (abhi fallback sirf English mein hai).
- [x] OCCUPATION wale reason ko letter mein soft karna.
- [ ] Live demo deploy (Streamlit Cloud / HF Spaces).
