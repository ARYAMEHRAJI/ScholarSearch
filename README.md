# ScholarSearch - تکلیف عملی ۱ بازیابی اطلاعات

آریا مهراجی (Arya Mehraji) - کد دانشجویی: 401152588

این پروژه یک موتور جست‌وجوی ساده برای مقاله‌های علمی است. فایل‌های داده در پوشه‌ی data هستند.

## نصب
پایتون 3.10 یا جدیدتر لازم است.

    pip install -r requirements.txt

اگر داده‌های NLTK (stopwords و wordnet) روی سیستم نباشند، خود کد آن‌ها را دانلود می‌کند.
اگر دانلود نشد، این دستور را اجرا کنید:

    python -m nltk.downloader stopwords wordnet omw-1.4

## اجرا
ساده‌ترین راه: نوت‌بوک ScholarSearch.ipynb را باز کنید و همه‌ی سلول‌ها را اجرا کنید.

یا از خط فرمان:

    python -c "from src.experiments import run_all; run_all()"

کل اجرا حدود ۲ تا ۳ دقیقه طول می‌کشد.

## خروجی‌ها
- results.json: نتیجه‌ی همه‌ی اجراهای بخش ۴ و ۵.۳
- report.pdf: گزارش پروژه
- outputs/zipf.png، outputs/heaps.png، outputs/correction_tau_lambda.png: نمودارها
- outputs/summary.json: خلاصه‌ی عددهای همه‌ی بخش‌ها
- index/: ایندکس فشرده‌ی ذخیره شده (دوباره از data.csv ساخته می‌شود)

## فایل‌های کد
- src/scholarsearch.py: تمیز کردن داده، توکن‌سازی، stopword و stemming
- src/spimi.py: ساخت بلوک‌های SPIMI و ادغام آن‌ها
- src/compression.py: کدهای VB و Gamma و چیدمان‌های دیکشنری
- src/storage.py: ساخت، ذخیره‌ی باینری و بارگذاری تنبل ایندکس
- src/query.py: parser پرس‌وجو و جست‌وجوی Boolean، عبارتی، نزدیکی و فیلدی
- src/tolerant.py: permuterm، k-gram و اصلاح غلط املایی
- src/evaluation.py: Precision، Recall و F1
- src/experiments.py: اجرای همه‌ی آزمایش‌ها و چاپ جدول‌ها
- src/report.py: ساخت report.pdf

همچنین می‌توان دستور python run_project.py را اجرا کرد. تست‌های ساده در پوشه‌ی tests هستند: python -m unittest discover -s tests
