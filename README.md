# ScholarSearch | تکلیف عملی بازیابی اطلاعات

موتور جست‌وجوی آموزشی برای مجموعه مقالات علمی. کدها تا حد ممکن با دستورهای ساده پایتون نوشته شده‌اند.

## وضعیت فعلی

این مخزن در حال توسعه است و هنوز نسخه نهایی تحویل نیست. پیاده‌سازی‌های پایه در دسترس‌اند:

- پیش‌پردازش متن و موقعیت واژه‌ها
- شمارش واژه‌ها و چهارچوب سیاست‌های Stopword
- ایندکس مکانی جداگانه عنوان و چکیده
- ساخت بلوک‌های SPIMI و ادغام k-way با heapq
- کدگذاری و رمزگشایی Variable Byte و Gamma
- معیارهای Precision، Recall و F1
- پایه Permuterm، K-gram و فاصله Damerau-Levenshtein

## ساختار

```
ScholarSearch/
├── data/                 # فایل‌های ورودی استاد
├── src/
│   ├── scholarsearch.py
│   ├── spimi.py
│   ├── compression.py
│   ├── evaluation.py
│   └── tolerant.py
├── tests/
├── ScholarSearch.ipynb
├── report_template.md
├── requirements.txt
└── README.md
```

## فایل‌های ورودی موردنیاز

این سه فایل باید در پوشه `data/` قرار بگیرند:

- `data.csv`
- `validation.json`
- `tolerant_queries.json`

فعلاً فقط راهنمای پوشه در مخزن قرار دارد؛ فایل‌های خام استاد هنوز در GitHub بارگذاری نشده‌اند.

## نصب و اجرای آزمون‌ها

Python 3.10 یا جدیدتر:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## اجرای Notebook

در محیطی که Jupyter نصب است:

```bash
jupyter notebook ScholarSearch.ipynb
```

## نکته مهم درباره تحویل

کدهای فعلی پایه و آموزشی هستند، نه تکمیل نهایی همه بندهای صورت تکلیف. مواردی مانند parser کامل recursive-descent، چهار چیدمان دیکشنری، ذخیره باینری و decode تنبل، مدل noisy-channel با حداقل ۳۰۰ نمونه مصنوعی، تمام جدول‌های ارزیابی و نمودارها باید تکمیل و با اجرای Notebook تأیید شوند. هیچ عدد آزمایش‌نشده‌ای نباید در گزارش نهایی نوشته شود.

موتورهای جست‌وجوی آماده مانند Lucene، Whoosh و Gensim استفاده نمی‌شوند. الگوریتم‌های اصلی باید توسط خود پروژه پیاده‌سازی شوند.
