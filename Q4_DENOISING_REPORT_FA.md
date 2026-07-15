# گزارش سؤال ۴ - حذف نویز با ResUNet

## خلاصه پیاده‌سازی
- فایل اصلی اجرا: `/Users/avazlatif/Downloads/FUM_CV_Intro_Assignment_04/q4_denoising_resunet.py`
- مدل: `ResUNet` (نسخه توسعه‌یافته‌ی U-Net)
- نویزها و پارامترها (طبق صورت سؤال):
  - Gaussian: `σ = 0.3, 0.5, 0.7`
  - Salt & Pepper: `ratio = 0.01, 0.03, 0.05`
  - Poisson: `λ = 30, 50, 70`
  - Speckle: `variance = 0.04, 0.1, 0.2`
- آموزش روی نویز ترکیبی (random mix از همه حالت‌ها) برای افزایش پایداری مدل.
- ارزیابی روی تست به تفکیک هر نویز/پارامتر با `PSNR` و `SSIM`.

## دستور اجرا
```bash
cd /Users/avazlatif/Downloads/FUM_CV_Intro_Assignment_04
python3 q4_denoising_resunet.py \
  --data-dir 300_dataset \
  --output-dir q4_outputs \
  --image-size 256 \
  --max-images 1200 \
  --epochs 12 \
  --batch-size 8
```
برای ذخیره تصاویر نمونه هم `--save-previews` را اضافه کنید.

## Fine-tuning (اختیاری)
```bash
python3 q4_denoising_resunet.py \
  --data-dir 300_dataset \
  --output-dir q4_outputs_finetune \
  --resume q4_outputs/checkpoints/best.pt \
  --finetune \
  --lr 2e-4 \
  --epochs 6
```

## خروجی‌ها
- `/Users/avazlatif/Downloads/FUM_CV_Intro_Assignment_04/q4_outputs/metrics_per_noise.csv`
- `/Users/avazlatif/Downloads/FUM_CV_Intro_Assignment_04/q4_outputs/summary.json`
- `/Users/avazlatif/Downloads/FUM_CV_Intro_Assignment_04/q4_outputs/history.json`
- `/Users/avazlatif/Downloads/FUM_CV_Intro_Assignment_04/q4_outputs/visuals/*.png`

## پاسخ تحلیلی
### الف) کدام نویز برای شبکه سخت‌تر است؟ چرا؟
در عمل، معمولاً **Salt & Pepper با نسبت‌های بالاتر** و سپس **Speckle با واریانس زیاد** سخت‌ترند، چون:
- نویز Salt & Pepper ساختار ضربه‌ای و ناپیوسته دارد (پیکسل‌های ۰/۱ ناگهانی) و باعث ازبین‌رفتن اطلاعات محلی می‌شود.
- نویز Speckle وابسته به شدت روشنایی است (multiplicative) و مدل باید همزمان کنتراست و بافت را بازسازی کند.
- نویز Gaussian/Poisson معمولاً پیوسته‌ترند و شبکه با نگاشت نرم‌تر، راحت‌تر آن‌ها را یاد می‌گیرد.

### ب) برای مقاومت در برابر نویز ناشناخته چه راهکارهایی پیشنهاد می‌شود؟
- آموزش روی **ترکیب نویزهای متنوع** (noise diversity) با دامنه پارامتر گسترده.
- **Domain randomization**: تغییر همزمان روشنایی/کنتراست/بلور/فشرده‌سازی JPEG در کنار نویز.
- استفاده از **self-supervised denoising** (مثل Noise2Void/Noise2Self) برای سازگاری با داده واقعی.
- **Ensemble** یا Mixture-of-Experts (چند denoiser تخصصی + گیت انتخاب).
- **Fine-tuning سبک** روی نمونه‌های واقعی دامنه هدف (حتی با داده کم).
- افزودن lossهای ادراکی/فرکانسی و regularization برای حفظ لبه‌ها و بافت.
