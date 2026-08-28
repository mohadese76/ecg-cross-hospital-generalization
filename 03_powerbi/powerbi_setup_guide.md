# راهنمای Power BI — پروژه Cross-Hospital Generalization Test

هدف این داشبورد: نشون دادن اینکه فیچرهای فیزیک‌محور در برابر دیتاست جدید (بیمارستان/دستگاه متفاوت) چقدر بهتر از فیچرهای کلاسیک دووم میارن.

## اتصال
مثل پروژه‌های قبلی: export به CSV یا اتصال مستقیم ODBC به `generalization_project.db`.

## صفحه ۱ — "The Headline: Does Physics Generalize?"
- **نمودار میله‌ای دوگانه (Grouped Bar Chart)**: `feature_set` روی X، دو مقدار `ptb_in_domain_auc` و `mitbih_zero_shot_auc` روی Y، کنار هم برای هر feature set. این نمودار تنهایی کل ایده‌ی پروژه رو نشون می‌ده — می‌بینی کدوم میله‌ها بیشتر افت کردن.
- **کارت KPI**: `relative_drop_pct` برای `Classical only` در مقابل `Full (+ Physics-informed)` — دو کارت کنار هم بذار تا مقایسه‌ی مستقیم دیده بشه.
- یک متن‌باکس با نتیجه‌ی نهایی (بعد از اجرا با عدد واقعی پر کن): *"Classical features lost [X]% of their AUC moving to a new hospital's data; the physics-informed feature set lost only [Y]%."*

## صفحه ۲ — "Two ROC Curves, One Model"
- **نمودار خطی با دو سری**: از `roc_curve_points`، `fpr` روی X و `tpr` روی Y، با `dataset` به‌عنوان Legend — این دو منحنی ROC (PTB in-domain، MIT-BIH zero-shot) رو روی هم نشون می‌ده. فاصله‌ی بین دو منحنی = میزان افت عملکرد.

## صفحه ۳ — "Beyond AUC: Is the Model Still Trustworthy?" (کالیبراسیون)
این صفحه سؤال متفاوتی از صفحه‌ی ۱ می‌پرسه: مدل درست رتبه‌بندی می‌کنه (AUC)، ولی آیا اعداد احتمالی که می‌ده هنوز قابل‌اعتمادن؟
- **نمودار خطی (Reliability Diagram)**: از `calibration_curve`، `mean_predicted_prob` روی X، `observed_frequency` روی Y، با `dataset` به‌عنوان Legend — یک خط مورب ۴۵ درجه (y=x) هم اضافه کن که نشون‌دهنده‌ی «کالیبراسیون کامل» باشه. هرچی خط یک دیتاست از خط مورب دورتر باشه، یعنی کالیبراسیونش بدتره.
- **کارت KPI**: `brier_score_ptb` و `brier_score_mitbih` کنار هم، از `model_summary` — عدد کمتر یعنی کالیبراسیون بهتر.
- یک متن‌باکس: *"AUC alone can look stable while predicted probabilities become unreliable in a new domain — this page checks that separately."*

## نکته‌ی مهم برای اعتبار
حتماً زیر نمودار اول یک یادداشت بذار:
> "Zero-shot: the model was trained ONLY on PTB data and evaluated on MIT-BIH with no retraining, no fine-tuning, and no re-fit scaler."
این جمله دقیقاً چیزیه که تفاوت بین یک ادعای واقعی و یک محک ساده‌لوحانه رو نشون می‌ده.
