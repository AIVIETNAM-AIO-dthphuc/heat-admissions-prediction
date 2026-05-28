# Heat Related Admissions Prediction

Project du doan `heat_related_admissions` tu dataset
`global_climate_health_impact_tracker_2015_2025.csv`.

Repo nay gom pipeline train/evaluate 3 model va 2 ung dung Streamlit:

- `app.py`: demo du doan tung sample.
- `model_comparison_app.py`: dashboard visualize so sanh cac model.
- `error_analysis_app.py`: dashboard phan tich loi cua XGBoost.

## Cau truc thu muc

```text
code/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|-- outputs/
|   |-- models/
|   |-- predictions/
|   `-- metrics/
|-- src/
|-- app.py
|-- model_comparison_app.py
|-- error_analysis_app.py
|-- main.py
|-- requirements.txt
`-- README.md
```

## Chuan bi dataset

Dat file dataset vao:

```text
data/raw/global_climate_health_impact_tracker_2015_2025.csv
```

## Cai dat moi truong

Mo PowerShell tai thu muc root cua project, vi du:

```powershell
cd "E:\CS114 - Project\code"
```

Tao virtual environment:

```powershell
python -m venv .venv
```

Kich hoat virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Neu PowerShell bao loi chan script, chay lenh sau roi kich hoat lai:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Cap nhat pip:

```powershell
python -m pip install --upgrade pip
```

Cai cac thu vien can thiet:

```powershell
pip install -r requirements.txt
```

## Train va danh gia model

Chay pipeline train/evaluate:

```powershell
python main.py
```

Lenh nay se tao/cap nhat cac file trong:

```text
outputs/models/
outputs/predictions/
outputs/metrics/
```

## Chay Streamlit app

Demo du doan tung sample:

```powershell
streamlit run app.py
```

Dashboard visualize so sanh model:

```powershell
streamlit run model_comparison_app.py
```

Dashboard Error Analysis cho XGBoost:

```powershell
streamlit run error_analysis_app.py
```

## Cac lenh chay nhanh

Lan dau cai project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
streamlit run app.py
```

Chay lai app du doan:

```powershell
streamlit run app.py
```

Chay dashboard so sanh model:

```powershell
streamlit run model_comparison_app.py
```

Chay dashboard phan tich loi XGBoost:

```powershell
streamlit run error_analysis_app.py
```

## Thoat va xoa virtual environment

Thoat venv:

```powershell
deactivate
```

Xoa venv:

```powershell
Remove-Item -Recurse -Force .venv
```

## Ghi chu

- Neu da co san model trong `outputs/models/`, ban co the chay Streamlit ngay.
- Neu thay doi code preprocessing/model, nen chay lai `python main.py`.
- File `requirements.txt` chua cac thu vien cho pipeline, notebook va Streamlit.
