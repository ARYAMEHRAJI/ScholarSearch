# ScholarSearch

# # معرفی_پروژه
موتور جست‌وجوی آموزشی برای مجموعه مقاله‌های علمی تکلیف بازیابی اطلاعات.

# # نصب_و_آماده‌سازی
Python 3.10 یا جدیدتر نصب باشد. در پوشه اصلی مخزن اجرا کنید:

\`\`\`bash
python -m pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
\`\`\`

# # اجرای_آزمون‌ها
\`\`\`bash
python -m unittest discover -s tests -v
\`\`\`

# # اجرای_پروژه
فایل‌های استاد در پوشه data قرار دارند. برای ساخت ایندکس و اجرای آزمایش‌ها:

\`\`\`bash
python run_project.py
\`\`\`

# # خروجی‌ها
- results.json: مجموعه نتایج جست‌وجو
- report.pdf: گزارش اولیه ساخته‌شده از اجرای برنامه
- outputs/statistics.json: آمار واژگان و نقاط نمودار
- outputs/zipf.png و outputs/heaps.png: نمودارهای Zipf و Heaps
- outputs/spimi_budget_report.json: مقایسه بودجه‌های SPIMI
- outputs/compression_report.json: اندازه‌های فشرده‌سازی
- outputs/metrics.json: معیارهای Precision و Recall و F1
- outputs/robustness_report.json: مقایسه جست‌وجوی سالم، غلط‌دار و اصلاح‌شده
- outputs/index files: فایل‌های باینری posting و metadata

# # روش_ساده_یادگیری
کدهای اصلی در src/complete.py قرار دارند. بالای هر بخش یک هشتگ فارسی نوشته شده است. ابتدا عنوان بخش را بخوانید، سپس تابع‌های همان بخش را بررسی کنید.

# # محدودیت‌های_نسخه
این شاخه پیاده‌سازی ساده و قابل توسعه پروژه است. پیش از تحویل نهایی باید خروجی اجرای واقعی داده‌های استاد بازبینی شود. به‌ویژه اندازه‌گیری‌های دقیق چهار چیدمان واژه‌نامه، تحلیل کامل stemming و lemmatization، مدل noisy-channel در برابر همه تایپوها، پنج پرس‌وجوی سفارشی و گزارش نهایی باید با صورت تکلیف تطبیق داده شوند. هیچ نتیجه‌ای را بدون اجرای نوت‌بوک به‌عنوان عدد نهایی گزارش نکنید.
