# ScholarSearch — پروژه عملی بازیابی اطلاعات

این پروژه یک موتور بازیابی اطلاعات آموزشی برای مجموعه مقالات علمی استاد است. کدها تا حد ممکن ساده و قابل توضیح نوشته شده‌اند.

## فایل‌های داده
فایل‌های اصلی استاد در پوشه data قرار دارند:
- data.csv
- validation.json
- tolerant_queries.json
- MIR_Assignment1.pdf (صورت تکلیف)

## نصب و اجرای کامل
Python 3.10 یا جدیدتر لازم است.

    python -m pip install -r requirements.txt
    python run_project.py

خروجی‌ها در پوشه outputs ساخته می‌شوند:
- results.json: نتایج عددی واقعی اجرای پروژه
- report.pdf و report.txt: گزارش
- zipf.png و heaps.png: نمودارها
- index.bin: ایندکس سریال‌شده
- index.jsonl و index.jsonl.offsets.json: ذخیره‌سازی gap-based و بازیابی تنبل postingها
- ScholarSearch_Submission.zip: بسته نهایی پروژه

## اجرای آزمون‌ها

    python -m unittest discover -s tests -v

## اجزای پیاده‌سازی
1. نرمال‌سازی، Tokenization و حفظ موقعیت واژه‌ها
2. چهار سیاست Stopword با برچسب‌های S0 تا S3
3. Stemming و Lemmatization آموزشی و قاعده‌محور
4. آمار توزیع واژه‌ها و نمودارهای Zipf و Heaps
5. ساخت و ادغام بلوک‌های SPIMI با سه اندازه بلوک
6. چهار نمایش دیکشنری: آرایه مرتب، جدول درهم‌سازی، بلوکی و Front Coding
7. ذخیره‌سازی gap-based و بازیابی تنبل postingها با offset
8. کدگذاری Variable Byte و Gamma و آزمون رفت‌وبرگشت
9. جست‌وجوی AND، OR، NOT، عبارت دقیق، نزدیکی واژه‌ها و فیلد
10. Wildcard با Permuterm و K-gram و اصلاح غلط املایی
11. آزمایش Noisy Channel با ۳۰۰ نمونه مصنوعی و seed ثابت
12. ارزیابی پرس‌وجوهای فایل validation با Precision، Recall و F1

## نکته علمی
Stemming و Lemmatization این نسخه، پیاده‌سازی‌های سبک و قاعده‌محور هستند و جایگزین کامل تحلیل صرفی زبان طبیعی نیستند. نتایج عددی فقط هنگام اجرای کد روی فایل داده واقعی ساخته می‌شوند.

در بسته نهایی فایل‌های موقت Python مانند __pycache__ و فایل‌های pyc قرار نمی‌گیرند تا تحویل تمیز و سبک بماند.

## محدودیت اجرایی
برای حفظ سادگی و قابلیت توضیح، موتور جست‌وجو و ساختارهای اصلی با Python پیاده‌سازی شده‌اند. index.bin نسخه سریال‌شده ایندکس است و برای بارگذاری مجدد با pickle استفاده می‌شود.
