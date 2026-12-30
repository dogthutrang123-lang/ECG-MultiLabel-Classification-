
import sys
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go


# ============================================================
# 1. PROJECT PATH AND IMPORTS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data import (
    load_metadata,
    build_table,
    split_table,
    read_ecg,
    TARGET_LABELS
)

from src.signal import filter_ecg
from src.features import extract_features
from src.models import train_cnn, train_rf
from src.predict import load_model, predict


# ============================================================
# 2. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ECG Research Platform",
    page_icon="🫀",
    layout="wide"
)

st.title("🫀 ECG Research & Application Platform")

st.caption(
    "PTB-XL · Multi-label ECG diagnostic classification · "
    "Research prototype"
)


# ============================================================
# 3. CONFIGURATION
# ============================================================

DEFAULT_DATA_PATH = str(PROJECT_DIR / "data")
ART = PROJECT_DIR / "artifacts"

ART.mkdir(exist_ok=True)

with st.sidebar:
    st.header("Configuration")

    root = st.text_input(
        "PTB-XL folder",
        value=DEFAULT_DATA_PATH
    )

    page = st.radio(
        "Modules",
        [
            "Dashboard",
            "Dataset analysis",
            "ECG signal viewer",
            "Model training",
            "Evaluation",
            "ECG prediction",
            "Methodology"
        ]
    )


# ============================================================
# 4. DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def metadata(path):
    return load_metadata(path)


def data():
    try:
        db, scp = metadata(root)
        df = build_table(db, scp)

        if df.empty:
            st.error(
                "Không tìm thấy bản ghi có nhãn thuộc "
                "NORM, MI, STTC, CD hoặc HYP."
            )
            st.stop()

        return db, scp, df

    except Exception as e:
        st.error(f"Cannot load dataset: {e}")

        st.info(
            "Thư mục dữ liệu phải chứa "
            "ptbxl_database.csv, scp_statements.csv, "
            "records100 và records500."
        )

        st.stop()


# ============================================================
# 5. EXPERIMENT RESULT VISUALIZATION
# ============================================================

def show_experiment(folder):

    folder = Path(folder)

    st.markdown(f"### Kết quả: `{folder.name}`")

    metrics_file = folder / "metrics.json"
    per_file = folder / "per_label_metrics.csv"

    if not metrics_file.exists() or not per_file.exists():
        st.warning(
            "Thư mục này chưa có đủ tệp kết quả để hiển thị."
        )
        return

    summary = json.loads(
        metrics_file.read_text(encoding="utf-8")
    )

    per = pd.read_csv(per_file)

    keys = [
        ("macro_f1", "Macro F1"),
        ("micro_f1", "Micro F1"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("hamming_loss", "Hamming Loss")
    ]

    cols = st.columns(len(keys))

    for col, (key, label) in zip(cols, keys):

        if key in summary and summary[key] is not None:

            col.metric(
                label,
                f"{summary[key]:.4f}"
            )

    # Training history

    history_file = folder / "training_history.json"

    if history_file.exists():

        hist = pd.DataFrame(
            json.loads(
                history_file.read_text(encoding="utf-8")
            )
        )

        if not hist.empty:

            st.markdown("#### Training Loss")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=hist["epoch"],
                    y=hist["train_loss"],
                    mode="lines+markers",
                    name="Train Loss"
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=hist["epoch"],
                    y=hist["val_loss"],
                    mode="lines+markers",
                    name="Validation Loss"
                )
            )

            fig.update_layout(
                xaxis_title="Epoch",
                yaxis_title="BCE Loss",
                height=360,
                legend=dict(orientation="h")
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # Per-label metrics

    st.markdown("#### Metrics by Diagnostic Class")

    metric_cols = [
        c for c in [
            "precision",
            "recall",
            "f1",
            "specificity"
        ]
        if c in per.columns
    ]

    if metric_cols:

        chart = per.melt(
            id_vars="label",
            value_vars=metric_cols,
            var_name="Metric",
            value_name="Score"
        )

        fig = go.Figure()

        for metric in metric_cols:

            part = chart[chart.Metric == metric]

            fig.add_trace(
                go.Bar(
                    x=part.label,
                    y=part.Score,
                    name=metric.capitalize()
                )
            )

        fig.update_layout(
            barmode="group",
            yaxis=dict(
                title="Score",
                range=[0, 1]
            ),
            height=380,
            legend=dict(orientation="h")
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Confusion statistics

    st.markdown("#### Binary Classification Statistics")

    confusion_cols = [
        c for c in ["tp", "fp", "tn", "fn"]
        if c in per.columns
    ]

    if confusion_cols:

        fig = go.Figure()

        for col in confusion_cols:

            fig.add_trace(
                go.Bar(
                    x=per.label,
                    y=per[col],
                    name=col.upper()
                )
            )

        fig.update_layout(
            barmode="group",
            yaxis_title="Number of records",
            height=360,
            legend=dict(orientation="h")
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Random Forest feature importance

    fi_file = folder / "feature_importance.csv"

    if fi_file.exists():

        fi = pd.read_csv(fi_file)

        fi = fi.head(15).sort_values("importance")

        st.markdown(
            "#### Top 15 Random Forest Features"
        )

        fig = go.Figure(
            go.Bar(
                x=fi.importance,
                y=fi.feature,
                orientation="h"
            )
        )

        fig.update_layout(
            xaxis_title="Feature importance",
            height=480
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("#### Detailed Metrics")

    st.dataframe(
        per,
        use_container_width=True
    )

    st.download_button(
        "Download per-label metrics CSV",
        per_file.read_bytes(),
        file_name=folder.name + "_metrics.csv",
        key="download_" + folder.name
    )


# ============================================================
# 6. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.subheader("Research Dashboard")

    st.markdown(
        """
        Quy trình nghiên cứu:

        Dataset → Label mapping → Signal processing →
        Model training → Evaluation → ECG prediction.
        """
    )

    db, scp, df = data()

    labels = TARGET_LABELS

    c = st.columns(4)

    c[0].metric(
        "Total ECG records",
        f"{len(db):,}"
    )

    c[1].metric(
        "Patients",
        f"{db.patient_id.nunique():,}"
    )

    c[2].metric(
        "Records with target labels",
        f"{len(df):,}"
    )

    c[3].metric(
        "Diagnostic classes",
        len(labels)
    )

    st.write(
        "**Target labels:** "
        "NORM · MI · STTC · CD · HYP"
    )

    st.write(
        "**Official split:** "
        "Train folds 1–8 · Validation fold 9 · Test fold 10."
    )

    st.info(
        "Các nhãn hiện tại là 5 nhóm chẩn đoán "
        "của PTB-XL, không phải 5 loại rối loạn nhịp tim."
    )


# ============================================================
# 7. DATASET ANALYSIS
# ============================================================

elif page == "Dataset analysis":

    st.subheader("Dataset Analysis")

    db, scp, df = data()

    labels = TARGET_LABELS

    # Label descriptions

    desc = (
        scp["description"].to_dict()
        if "description" in scp.columns
        else {}
    )

    label_table = pd.DataFrame({
        "Diagnostic class": labels,
        "Description": [
            {
                "NORM": "Normal ECG",
                "MI": "Myocardial infarction",
                "STTC": "ST/T change",
                "CD": "Conduction disturbance",
                "HYP": "Hypertrophy"
            }.get(label, "")
            for label in labels
        ]
    })

    st.markdown("#### Target diagnostic classes")

    st.dataframe(
        label_table,
        use_container_width=True
    )

    # Label distribution

    chosen = st.multiselect(
        "Select diagnostic classes",
        labels,
        default=labels
    )

    if chosen:

        y = np.asarray([
            [
                int(label in record_labels)
                for label in chosen
            ]
            for record_labels in df["_labels"]
        ])

        summary = pd.DataFrame({
            "label": chosen,
            "positive": y.sum(axis=0),
            "negative": len(y) - y.sum(axis=0),
            "prevalence": y.mean(axis=0)
        })

        summary["imbalance_ratio"] = (
            summary["negative"] /
            summary["positive"].clip(lower=1)
        )

        st.markdown("#### Label distribution")

        st.dataframe(
            summary,
            use_container_width=True
        )

        fig = go.Figure(
            go.Bar(
                x=summary.label,
                y=summary.positive
            )
        )

        fig.update_layout(
            title="Positive records by class",
            yaxis_title="Number of records"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Label co-occurrence

        co = pd.DataFrame(
            y.T @ y,
            index=chosen,
            columns=chosen
        )

        st.markdown("#### Label co-occurrence")

        fig = go.Figure(
            go.Heatmap(
                z=co.values,
                x=chosen,
                y=chosen,
                colorscale="Blues"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Official split

    st.markdown("#### Patient-level data split")

    sp = split_table(df)

    split_summary = pd.DataFrame({
        "Split": [
            "Train",
            "Validation",
            "Test"
        ],
        "Records": [
            len(sp[k])
            for k in ["train", "val", "test"]
        ],
        "Patients": [
            sp[k].patient_id.nunique()
            for k in ["train", "val", "test"]
        ]
    })

    st.dataframe(
        split_summary,
        use_container_width=True
    )

    st.success(
        "Đã kiểm tra không trùng patient_id giữa ba tập."
    )


# ============================================================
# 8. ECG SIGNAL VIEWER
# ============================================================

elif page == "ECG signal viewer":

    st.subheader("12-lead ECG Viewer")

    db, scp, df = data()

    fs = st.selectbox(
        "Sampling rate",
        [100, 500]
    )

    i = st.number_input(
        "Row index",
        min_value=0,
        max_value=max(0, len(df) - 1),
        value=0
    )

    if st.button("Load ECG"):

        try:

            x, rate = read_ecg(
                df.iloc[int(i)],
                root,
                fs
            )

            st.session_state["ecg_signal"] = x
            st.session_state["ecg_fs"] = rate
            st.session_state["ecg_record"] = int(
                df.iloc[int(i)].ecg_id
            )

            st.success("ECG loaded successfully.")

        except Exception as e:

            st.error(str(e))

    if "ecg_signal" in st.session_state:

        x = st.session_state["ecg_signal"]
        rate = st.session_state["ecg_fs"]

        names = [
            "I", "II", "III",
            "aVR", "aVL", "aVF",
            "V1", "V2", "V3",
            "V4", "V5", "V6"
        ]

        t = np.arange(len(x)) / rate

        fig = go.Figure()

        for j, n in enumerate(names):

            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=x[:, j] + j * 2,
                    mode="lines",
                    name=n
                )
            )

        fig.update_layout(
            height=680,
            title=(
                f"ECG {st.session_state['ecg_record']} "
                "· Display offset applied"
            ),
            xaxis_title="Time (s)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Tín hiệu được cộng offset theo chuyển đạo "
            "chỉ để hiển thị. Dữ liệu gốc không bị thay đổi."
        )

        # Filtering configuration

        st.markdown("#### Digital Signal Filtering")

        low = st.number_input(
            "Bandpass low cutoff (Hz)",
            min_value=0.1,
            max_value=float(rate / 2 - 1),
            value=0.5,
            step=0.1
        )

        default_high = min(
            45.0,
            float(rate / 2 - 1)
        )

        high = st.number_input(
            "Bandpass high cutoff (Hz)",
            min_value=float(low + 0.1),
            max_value=float(rate / 2 - 0.1),
            value=default_high,
            step=1.0
        )

        use_notch = st.checkbox(
            "Apply power-line notch"
        )

        notch = st.selectbox(
            "Notch frequency",
            [50, 60],
            index=0,
            disabled=not use_notch
        )

        if use_notch and notch >= rate / 2:

            st.warning(
                f"Không thể lọc Notch {notch} Hz "
                f"với dữ liệu {rate} Hz vì tần số Nyquist "
                f"là {rate / 2} Hz."
            )

        if st.button("Filter and compare"):

            try:

                filtered = filter_ecg(
                    x,
                    rate,
                    low,
                    high,
                    notch if use_notch else None
                )

                fig2 = go.Figure()

                for j, n in enumerate(names):

                    fig2.add_trace(
                        go.Scatter(
                            x=t,
                            y=filtered[:, j] + j * 2,
                            mode="lines",
                            name=n
                        )
                    )

                fig2.update_layout(
                    height=680,
                    title="Filtered ECG",
                    xaxis_title="Time (s)"
                )

                st.plotly_chart(
                    fig2,
                    use_container_width=True
                )

                st.caption(
                    "Sử dụng zero-phase forward-backward filtering. "
                    "Cần đánh giá ảnh hưởng lên hình thái P-QRS-T."
                )

            except Exception as e:

                st.exception(e)


# ============================================================
# 9. MODEL TRAINING
# ============================================================

elif page == "Model training":

    st.subheader("Train and Compare Models")

    db, scp, df = data()

    labels = TARGET_LABELS

    selected = st.multiselect(
        "Study diagnostic classes",
        labels,
        default=labels
    )

    fs = st.selectbox(
        "Signal sampling rate",
        [100, 500]
    )

    limit = st.number_input(
        "Max train records (0 = all)",
        min_value=0,
        value=1000,
        step=500
    )

    epochs = st.slider(
        "CNN epochs",
        1,
        50,
        10
    )

    batch = st.selectbox(
        "Batch size",
        [16, 32, 64],
        index=1
    )

    c1, c2 = st.columns(2)

    if c1.button(
        "Train 1D CNN",
        disabled=not selected
    ):

        with st.spinner(
            "Training CNN 1D and evaluating..."
        ):

            try:

                exp = train_cnn(
                    df,
                    root,
                    selected,
                    fs,
                    int(limit),
                    epochs,
                    batch
                )

                st.session_state[
                    "last_training_experiment"
                ] = str(exp)

                st.success(
                    f"Training completed: {exp}"
                )

            except Exception as e:

                st.exception(e)

    if c2.button(
        "Train Random Forest",
        disabled=not selected
    ):

        with st.spinner(
            "Extracting features and training Random Forest..."
        ):

            try:

                exp = train_rf(
                    df,
                    root,
                    selected,
                    fs,
                    int(limit)
                )

                st.session_state[
                    "last_training_experiment"
                ] = str(exp)

                st.success(
                    f"Training completed: {exp}"
                )

            except Exception as e:

                st.exception(e)

    st.caption(
        "Nên bắt đầu với giới hạn dữ liệu nhỏ để kiểm tra "
        "pipeline trước khi huấn luyện toàn bộ."
    )

    st.divider()

    st.subheader("Training and Evaluation Results")

    experiments = sorted(
        [
            p for p in ART.iterdir()
            if p.is_dir()
            and (p / "metrics.json").exists()
        ],
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    if experiments:

        last = st.session_state.get(
            "last_training_experiment"
        )

        default_idx = next(
            (
                i for i, p in enumerate(experiments)
                if str(p) == last
            ),
            0
        )

        selected_exp = st.selectbox(
            "Select experiment",
            experiments,
            index=default_idx,
            format_func=lambda p: p.name,
            key="training_result_selector"
        )

        show_experiment(selected_exp)

    else:

        st.info(
            "Chưa có kết quả huấn luyện."
        )


# ============================================================
# 10. EVALUATION
# ============================================================

elif page == "Evaluation":

    st.subheader("Test-set Evaluation")

    exps = [
        p for p in ART.iterdir()
        if p.is_dir()
        and (p / "metrics.json").exists()
    ]

    if not exps:

        st.info(
            "Chưa có kết quả. Hãy huấn luyện mô hình trước."
        )

    else:

        p = st.selectbox(
            "Experiment",
            exps,
            format_func=lambda x: x.name
        )

        st.json(
            json.loads(
                (p / "metrics.json").read_text(
                    encoding="utf-8"
                )
            )
        )

        per_file = p / "per_label_metrics.csv"

        if per_file.exists():

            st.dataframe(
                pd.read_csv(per_file),
                use_container_width=True
            )

            st.download_button(
                "Download per-label metrics CSV",
                per_file.read_bytes(),
                file_name=p.name + "_metrics.csv"
            )


# ============================================================
# 11. ECG PREDICTION
# ============================================================

elif page == "ECG prediction":

    st.subheader("Multi-label ECG Prediction")

    mode = st.radio(
        "Input",
        [
            "Choose PTB-XL record",
            "Upload CSV (12 leads)"
        ]
    )

    x = None
    fs = None

    if mode == "Choose PTB-XL record":

        db, scp, df = data()

        fs = st.selectbox(
            "Sampling rate",
            [100, 500]
        )

        idx = st.number_input(
            "Record row",
            min_value=0,
            max_value=max(0, len(df) - 1),
            value=0
        )

        if st.button("Load selected record"):

            try:

                x, fs = read_ecg(
                    df.iloc[int(idx)],
                    root,
                    fs
                )

                st.session_state["new_x"] = x
                st.session_state["new_fs"] = fs

                st.success("ECG loaded successfully.")

            except Exception as e:

                st.error(str(e))

    else:

        up = st.file_uploader(
            "CSV with 12 columns, one time sample per row",
            type=["csv"]
        )

        fs = st.number_input(
            "CSV sampling rate",
            min_value=50,
            max_value=1000,
            value=100
        )

        if up:

            try:

                x = pd.read_csv(
                    up,
                    header=None
                ).values.astype("float32")

                if x.ndim != 2 or x.shape[1] != 12:

                    raise ValueError(
                        "CSV phải có đúng 12 cột."
                    )

                st.session_state["new_x"] = x
                st.session_state["new_fs"] = int(fs)

            except Exception as e:

                st.error(str(e))

    if "new_x" in st.session_state:

        exps = [
            p for p in ART.iterdir()
            if p.is_dir()
            and (
                (p / "model.pt").exists()
                or (p / "model.pkl").exists()
            )
        ]

        if exps:

            exp = st.selectbox(
                "Trained model",
                exps,
                format_func=lambda p: p.name
            )

            if st.button("Run prediction"):

                try:

                    result = predict(
                        st.session_state["new_x"],
                        st.session_state["new_fs"],
                        load_model(exp)
                    )

                    st.dataframe(
                        pd.DataFrame(result),
                        use_container_width=True
                    )

                except Exception as e:

                    st.exception(e)

        else:

            st.info(
                "Chưa có model artifact. "
                "Hãy huấn luyện mô hình trước."
            )

    st.warning(
        "Công cụ chỉ phục vụ nghiên cứu và thử nghiệm, "
        "không dùng để chẩn đoán hoặc quyết định điều trị."
    )


# ============================================================
# 12. METHODOLOGY
# ============================================================

elif page == "Methodology":

    st.subheader("Methodology and Reproducibility")

    st.markdown(
        """
        ### Dataset

        - Dataset: PTB-XL.
        - ECG input: 12-lead ECG.
        - Sampling rate: 100 Hz hoặc 500 Hz.
        - Metadata: `ptbxl_database.csv`.
        - SCP definitions: `scp_statements.csv`.

        ### Diagnostic label mapping

        Các mã SCP được chọn khi `diagnostic == 1`,
        sau đó ánh xạ qua `diagnostic_class` thành 5 nhóm:

        - NORM: Normal ECG.
        - MI: Myocardial infarction.
        - STTC: ST/T change.
        - CD: Conduction disturbance.
        - HYP: Hypertrophy.

        Đây là bài toán phân loại đa nhãn các nhóm chẩn đoán
        ECG, không đồng nhất với bài toán phân loại riêng
        các rối loạn nhịp tim.

        ### Data splitting

        - Training: folds 1–8.
        - Validation: fold 9.
        - Testing: fold 10.
        - Patient-level overlap is checked.

        ### Signal processing

        - Butterworth bandpass filtering.
        - Zero-phase forward-backward filtering.
        - Optional power-line notch filtering.
        - Cần đánh giá ảnh hưởng của lọc lên hình thái P-QRS-T.

        ### Model development

        - 1D Convolutional Neural Network.
        - Random Forest using handcrafted ECG features.
        - Multi-label prediction.

        ### Evaluation

        - Per-label Precision.
        - Recall.
        - F1-score.
        - Specificity.
        - AUROC.
        - Average Precision.
        - Macro and Micro metrics.

        ### Reproducibility and limitations

        - Threshold selection should use validation data only.
        - Test fold 10 should be reserved for final evaluation.
        - Normalization statistics should be estimated from
          training data only.
        - This prototype is not a medical device.
        - External validation is not implemented.
        """
    )
