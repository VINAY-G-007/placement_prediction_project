# Student Placement Prediction using Machine Learning & Django

This project trains multiple classification models on a placement dataset and serves the best model through a Django web app.

## Dataset placement
Put your CSV file inside `data/`.

## Expected target column
Set the target column in `scripts/train_model.py`:
- `TARGET_COLUMN = "status"` or
- `TARGET_COLUMN = "placed"`

## Training
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python scripts/train_model.py
python manage.py migrate
python manage.py runserver
```

## Pages
- Register
- Login
- Dashboard
- Prediction form
- Accuracy comparison
- Prediction result

## Notes
- `salary_package` / `salary` columns are automatically dropped if present, because the assignment focuses on placement classification and that column is usually missing for non-placed students.
- The trained best model is saved in `artifacts/`.
