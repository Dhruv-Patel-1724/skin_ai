# Skin AI – final (Windows)

## Start (easiest)
1. Extract the ZIP (right-click -> Extract All).
2. Double-click **start.bat**
   - first time: it installs everything automatically (internet needed, takes a while) and asks for an admin password
   - next times: it just starts the app
3. Browser opens at http://localhost:8501  (first start also downloads the AI models once)

Files: `setup.bat` (one-time install) · `run.bat` (start) · `start.bat` (does both) · `check_gpu.py` (is the GPU used?)

## Where is what
- `data/records.csv`  – CLIENT scans (name, phone, skin result, acne/pimple counts, recommended mask ids)
- `data/products.csv` – FACE-MASK catalogue (separate file on purpose; edit in Admin -> Face-mask products)
- `assets/masks/`     – mask photos
- `admin_password.txt` – created on first start. Keep private.

## Face-mask cards
After every scan the app picks 3 masks from the catalogue using skin type + acne + pimple result, and
shows photo, price, rating, reviews, "bought" text, why-for-you, ingredients and a Buy button.
**The 9 products shipped are SAMPLE data (fake ratings/prices).** Replace them with your real products in
Admin -> Face-mask products (or edit data/products.csv in Excel) and set `is_sample` to 0.

## Tuning (top of core/analyzer.py)
ACNE_CONF, RED_PIMPLE_CONTRAST, W_FULL ... and `python evaluate.py` to measure skin-type accuracy on your own photos.

## Privacy
Photos are not stored (SAVE_IMAGES=0). Admin page can delete a client's row. Put your contact in app.py (CONTACT).
This is not legal advice - ask a lawyer about DPDP before selling.
