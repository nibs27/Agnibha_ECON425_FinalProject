import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.calibration import calibration_curve
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from scipy.stats import randint, uniform
from xgboost import XGBClassifier

# --- 1. SETUP ---
st.set_page_config(page_title="ECON 425: EPL Market Efficiency", layout="wide")

DATA_PATH = Path("engineered_premier_league_data.csv")
ARTIFACT_PATH = Path("app_model_bundle.joblib")
ARTIFACT_VERSION = 2
REQUIRED_ODDS_COLS = ["PSCH", "PSCD", "PSCA", "PSH", "PSD", "PSA"]


def infer_pinnacle_home_probability(df):
    """Infer Pinnacle home-win probability from common implied-probability or odds columns."""
    implied_home_candidates = [
        "Pinnacle_Home_ImpliedProb",
        "PSH_ImpliedProb",
        "HomeImpliedProb_Pinnacle",
    ]
    implied_draw_candidates = [
        "Pinnacle_Draw_ImpliedProb",
        "PSD_ImpliedProb",
        "DrawImpliedProb_Pinnacle",
    ]
    implied_away_candidates = [
        "Pinnacle_Away_ImpliedProb",
        "PSA_ImpliedProb",
        "AwayImpliedProb_Pinnacle",
    ]

    odds_home_candidates = ["PSH", "PinnacleH", "Pinnacle_H_Odds"]
    odds_draw_candidates = ["PSD", "PinnacleD", "Pinnacle_D_Odds"]
    odds_away_candidates = ["PSA", "PinnacleA", "Pinnacle_A_Odds"]

    implied_home = next((c for c in implied_home_candidates if c in df.columns), None)
    implied_draw = next((c for c in implied_draw_candidates if c in df.columns), None)
    implied_away = next((c for c in implied_away_candidates if c in df.columns), None)

    if implied_home:
        if implied_draw and implied_away:
            total = (df[implied_home] + df[implied_draw] + df[implied_away]).replace(0, np.nan)
            return (df[implied_home] / total).clip(0, 1)
        return df[implied_home].clip(0, 1)

    odds_home = next((c for c in odds_home_candidates if c in df.columns), None)
    odds_draw = next((c for c in odds_draw_candidates if c in df.columns), None)
    odds_away = next((c for c in odds_away_candidates if c in df.columns), None)

    if odds_home and odds_draw and odds_away:
        inv_h = 1 / df[odds_home].replace(0, np.nan)
        inv_d = 1 / df[odds_draw].replace(0, np.nan)
        inv_a = 1 / df[odds_away].replace(0, np.nan)
        total = (inv_h + inv_d + inv_a).replace(0, np.nan)
        return (inv_h / total).clip(0, 1)

    return None


def infer_pinnacle_closing_probability(df):
    """Match notebook logic: derive no-vig home win probability from Pinnacle closing odds."""
    required_closing_cols = ["PSCH", "PSCD", "PSCA"]
    if not set(required_closing_cols).issubset(df.columns):
        return None

    implied_h_close = 1 / df["PSCH"].replace(0, np.nan)
    implied_d_close = 1 / df["PSCD"].replace(0, np.nan)
    implied_a_close = 1 / df["PSCA"].replace(0, np.nan)
    margin_close = (implied_h_close + implied_d_close + implied_a_close).replace(0, np.nan)
    return (implied_h_close / margin_close).clip(1e-6, 1 - 1e-6)


def infer_pinnacle_opening_probability(df):
    """Match notebook logic: derive no-vig home win probability from Pinnacle opening odds."""
    required_opening_cols = ["PSH", "PSD", "PSA"]
    if not set(required_opening_cols).issubset(df.columns):
        return None

    implied_h_open = 1 / df["PSH"].replace(0, np.nan)
    implied_d_open = 1 / df["PSD"].replace(0, np.nan)
    implied_a_open = 1 / df["PSA"].replace(0, np.nan)
    margin_open = (implied_h_open + implied_d_open + implied_a_open).replace(0, np.nan)
    return (implied_h_open / margin_open).clip(1e-6, 1 - 1e-6)


def expand_feature_name_for_laymen(feature_name):
    """Convert compact stat abbreviations into human-readable labels for charts."""
    side_map = {
        "Home": "Home",
        "Away": "Away",
    }
    stat_map = {
        "HS": "shots",
        "AS": "shots",
        "HST": "shots on target",
        "AST": "shots on target",
        "HC": "corners",
        "AC": "corners",
        "HF": "fouls committed",
        "AF": "fouls committed",
        "HY": "yellow cards",
        "AY": "yellow cards",
        "HR": "red cards",
        "AR": "red cards",
        "FTHG": "full-time goals",
        "FTAG": "full-time goals",
    }

    is_rolling = feature_name.endswith("_Rolling")
    base_name = feature_name.replace("_Rolling", "")
    parts = base_name.split("_")

    if len(parts) >= 2 and parts[0] in side_map and parts[1] in stat_map:
        label = f"{side_map[parts[0]]} {stat_map[parts[1]]}"
    else:
        label = " ".join(side_map.get(part, stat_map.get(part, part)) for part in parts)

    return label

def train_model_bundle():
    """Train models using notebook-equivalent logic and return all app artifacts."""
    df = pd.read_csv(DATA_PATH)
    features = [col for col in df.columns if "Rolling" in col]
    required_cols = {"HomeTeam", "AwayTeam", "Target_HomeWin"}

    if not features:
        raise ValueError("No rolling features were found in engineered_premier_league_data.csv")
    if not required_cols.issubset(df.columns):
        missing = sorted(required_cols - set(df.columns))
        raise ValueError(f"Missing required columns: {missing}")
    if not set(REQUIRED_ODDS_COLS).issubset(df.columns):
        missing_odds = sorted(set(REQUIRED_ODDS_COLS) - set(df.columns))
        raise ValueError(f"Missing required odds columns: {missing_odds}")
    
    df = df.dropna(subset=REQUIRED_ODDS_COLS + features).reset_index(drop=True)

    train_idx = int(len(df) * 0.7)
    val_idx = int(len(df) * 0.8)
    train_df = df.iloc[:train_idx]
    val_df = df.iloc[train_idx:val_idx]
    test_df = df.iloc[val_idx:]
    
    X_train = train_df[features]
    y_train = train_df["Target_HomeWin"]
    X_val = val_df[features]
    y_val = val_df["Target_HomeWin"]
    X_test = test_df[features]
    
    # --- STAGE 3: THE SCOUT MODEL (Feature Pruning) ---
    scout_model = XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1)
    scout_model.fit(X_train, y_train)
    
    importance_df = pd.DataFrame({'Feature': features, 'Importance': scout_model.feature_importances_})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)
    pruned_features = importance_df.head(len(features) // 2)['Feature'].tolist()
    
    # --- FINAL MODELS ON PRUNED FEATURES ---
    X_train_pruned = train_df[pruned_features]
    X_val_pruned = val_df[pruned_features]
    X_test_pruned = test_df[pruned_features]

    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), pruned_features)]
    )

    X_train_processed = preprocessor.fit_transform(X_train_pruned)
    X_val_processed = preprocessor.transform(X_val_pruned)
    X_test_processed = preprocessor.transform(X_test_pruned)
    
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(penalty="l1", solver="liblinear", random_state=42))
    ])
    model.fit(X_train_pruned, y_train)

    xgb_base = XGBClassifier(eval_metric="logloss", random_state=42)
    param_dist = {
        "n_estimators": randint(50, 400),
        "max_depth": randint(2, 9),
        "learning_rate": uniform(0.005, 0.15),
        "subsample": uniform(0.5, 0.5),
        "colsample_bytree": uniform(0.5, 0.5),
        "gamma": uniform(0.0, 0.5),
        "min_child_weight": randint(1, 10),
    }

    tscv = TimeSeriesSplit(n_splits=5)
    
    xgb_tuner = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=param_dist,
        n_iter=40,
        scoring="neg_log_loss",
        cv=tscv,
        random_state=42,
        n_jobs=-1,
    )
    xgb_tuner.fit(X_train_processed, y_train)

    final_params = xgb_tuner.best_params_.copy()
    final_params["n_estimators"] = 2000
    complex_model = XGBClassifier(
        **final_params,
        early_stopping_rounds=50,
        eval_metric="logloss",
        random_state=42,
    )
    complex_model.fit(
        X_train_processed,
        y_train,
        eval_set=[(X_val_processed, y_val)],
        verbose=False,
    )
    
    return {
        "artifact_version": ARTIFACT_VERSION,
        "df": df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "model": model,
        "scout_model": scout_model,
        "complex_model": complex_model,
        "all_features": features,
        "pruned_features": pruned_features,
        "X_test_processed": X_test_processed,
    }


@st.cache_resource(max_entries=1, show_spinner=False)
def read_current_bundle(artifact_mtime, data_mtime):
    """Return the saved bundle, or None if it was trained on other data. Rereads only when a file changes."""
    bundle = joblib.load(ARTIFACT_PATH)
    if bundle.get("artifact_version") != ARTIFACT_VERSION:
        return None
    # Compare the data, not file times: a git checkout sets those arbitrarily and forced a retrain on deploy.
    data = pd.read_csv(DATA_PATH).dropna(subset=REQUIRED_ODDS_COLS + bundle["all_features"]).reset_index(drop=True)
    return bundle if data.equals(bundle["df"]) else None


def load_or_train_model_bundle(force_retrain=False):
    """Load persisted model bundle from disk, retraining only when needed."""
    if ARTIFACT_PATH.exists() and not force_retrain:
        try:
            cached = read_current_bundle(ARTIFACT_PATH.stat().st_mtime, DATA_PATH.stat().st_mtime)
            if cached is not None:
                return cached, "loaded"
        except Exception:
            pass  # unreadable bundle: retrain below

    bundle = train_model_bundle()
    joblib.dump(bundle, ARTIFACT_PATH)
    return bundle, "trained"

try:
    with st.sidebar:
        st.subheader("Model Cache")
        force_retrain = st.button("Rebuild Cached Models")
        if ARTIFACT_PATH.exists():
            st.caption(f"Cached bundle found: {ARTIFACT_PATH.name}")
        else:
            st.caption("No cached bundle yet.")

    # Added a note so you know it's not frozen on first launch
    with st.spinner("Training models for the first time. This may take up to a minute."):
        bundle, load_mode = load_or_train_model_bundle(force_retrain=force_retrain)

    if load_mode == "trained":
        st.sidebar.success("Models retrained and cache updated.")
    else:
        st.sidebar.success("Loaded models from cache.")

    df = bundle["df"]
    train_df = bundle["train_df"]
    val_df = bundle["val_df"]
    test_df = bundle["test_df"]
    model = bundle["model"]
    scout_model = bundle["scout_model"]
    complex_model = bundle["complex_model"]
    all_features = bundle["all_features"]
    pruned_features = bundle["pruned_features"]
    X_test_processed = bundle["X_test_processed"]
    y_test = test_df["Target_HomeWin"]
    simple_proba_test = model.predict_proba(test_df[pruned_features])[:, 1]
    complex_proba_test = complex_model.predict_proba(X_test_processed)[:, 1]

    # --- 3. DASHBOARD UI ---
    st.title("Beat the Bookies? An ML Analysis")
    st.write(f"**Agnibha Bhattacharya** | Testing Market Efficiency across 11 EPL Seasons")

    st.divider()
    col_a, col_b = st.columns([1, 2])
    
    with col_a:
        st.subheader("Live Predictor")
        home = st.selectbox("Pick Home Team", sorted(df['HomeTeam'].unique()), index=0)
        away = st.selectbox("Pick Away Team", sorted(df['AwayTeam'].unique()), index=5)
        
        if home == away:
            st.warning("Please select two different teams.")
            st.metric(label=f"Chance of {home} Winning", value="N/A")
            st.progress(0.0)
            st.caption("A team cannot play against itself.")
        else:
            home_base = df[df['HomeTeam'] == home].tail(1)[pruned_features].copy()
            away_base = df[df['AwayTeam'] == away].tail(1)[pruned_features].copy()

            if home_base.empty or away_base.empty:
                st.warning("Not enough recent history found for one or both teams in this role.")
                st.metric(label=f"Chance of {home} Winning", value="N/A")
                st.progress(0.0)
                st.caption("Try another team matchup.")
            else:
                for col in pruned_features:
                    if 'Away' in col or 'away' in col.lower():
                        if not away_base.empty and not home_base.empty:
                            home_base[col] = away_base[col].values

                prob = model.predict_proba(home_base)[0][1]

                st.metric(label=f"Chance of {home} Winning", value=f"{prob:.1%}")
                st.progress(prob)
                st.caption("Based on recent team momentum.")

    with col_b:
        st.subheader("What is the AI thinking about?")
        st.write("We tested two different AI models. Here is what they paid attention to:")
        
        lasso_coeffs = model.named_steps['classifier'].coef_[0]
        lasso_df = pd.DataFrame({"Feature": pruned_features, "Coefficient": lasso_coeffs})
        lasso_nonzero = lasso_df[lasso_df["Coefficient"] != 0].copy()
        if lasso_nonzero.empty:
            lasso_nonzero = lasso_df.copy()
        lasso_nonzero["AbsCoef"] = lasso_nonzero["Coefficient"].abs()
        lasso_top = lasso_nonzero.sort_values("AbsCoef", ascending=False).head(12)

        lasso_top["Feature"] = lasso_top["Feature"].map(expand_feature_name_for_laymen)

        xgb_top = pd.DataFrame({
            "Feature": pruned_features,
            "Importance": complex_model.feature_importances_,
        }).sort_values("Importance", ascending=False).head(12)
        xgb_top["Feature"] = xgb_top["Feature"].map(expand_feature_name_for_laymen)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        sns.barplot(data=lasso_top, x="Coefficient", y="Feature", hue="Feature", palette="Blues_r", dodge=False, legend=False, errorbar=None, ax=axes[0])
        axes[0].set_title("The 'Simple' AI Strategy", fontweight="bold")
        axes[0].set_xlabel("Impact on Win Prediction")
        axes[0].set_ylabel("")

        sns.barplot(data=xgb_top, x="Importance", y="Feature", hue="Feature", palette="Greens_r", dodge=False, legend=False, errorbar=None, ax=axes[1])
        axes[1].set_title("The 'Complex' AI Strategy", fontweight="bold")
        axes[1].set_xlabel("Attention Given to Stat")
        axes[1].set_ylabel("")
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    tab1, tab2 = st.tabs(["The Final Leaderboard", "The Reality Check"])

    with tab1:
        st.write("### Can AI beat the Betting Market?")
        st.write("We compute out-of-sample log loss on the holdout set. Lower values are better.")

        simple_log_loss = log_loss(y_test, simple_proba_test, labels=[0, 1])
        complex_log_loss = log_loss(y_test, complex_proba_test, labels=[0, 1])
        pinnacle_home_prob = infer_pinnacle_closing_probability(test_df)
        pinnacle_open_prob = infer_pinnacle_opening_probability(test_df)
        pinnacle_log_loss = np.nan
        pinnacle_open_log_loss = np.nan
        if pinnacle_home_prob is not None:
            valid_idx = pinnacle_home_prob.notna()
            if valid_idx.any():
                pinnacle_log_loss = log_loss(
                    y_test[valid_idx],
                    pinnacle_home_prob[valid_idx].clip(1e-6, 1 - 1e-6),
                    labels=[0, 1],
                )
        if pinnacle_open_prob is not None:
            valid_idx_open = pinnacle_open_prob.notna()
            if valid_idx_open.any():
                pinnacle_open_log_loss = log_loss(
                    y_test[valid_idx_open],
                    pinnacle_open_prob[valid_idx_open].clip(1e-6, 1 - 1e-6),
                    labels=[0, 1],
                )

        leaderboard = [
            ("Simple AI Model", simple_log_loss),
            ("Complex AI Model", complex_log_loss),
            ("Pinnacle Closing", pinnacle_log_loss),
            ("Pinnacle Opening", pinnacle_open_log_loss),
        ]
        leaderboard_df = pd.DataFrame(leaderboard, columns=["Competitor", "Log Loss"]).dropna(subset=["Log Loss"])
        leaderboard_df = leaderboard_df.sort_values("Log Loss", ascending=True).reset_index(drop=True)

        best_name = leaderboard_df.iloc[0]["Competitor"]
        best_value = leaderboard_df.iloc[0]["Log Loss"]
        simple_delta = simple_log_loss - best_value
        complex_delta = complex_log_loss - best_value
        close_delta = pinnacle_log_loss - best_value if not np.isnan(pinnacle_log_loss) else np.nan
        open_delta = pinnacle_open_log_loss - best_value if not np.isnan(pinnacle_open_log_loss) else np.nan

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Simple AI Model", f"{simple_log_loss:.4f}", delta="the best" if simple_log_loss == best_value else f"{simple_delta:+.4f} vs best", delta_color="normal" if simple_log_loss == best_value else "inverse")
        c2.metric("Complex AI Model", f"{complex_log_loss:.4f}", delta="the best" if complex_log_loss == best_value else f"{complex_delta:+.4f} vs best", delta_color="normal" if complex_log_loss == best_value else "inverse")
        if np.isnan(pinnacle_log_loss):
            c3.metric("Pinnacle Closing", "N/A")
        else:
            c3.metric("Pinnacle Closing", f"{pinnacle_log_loss:.4f}", delta="the best" if pinnacle_log_loss == best_value else f"{close_delta:+.4f} vs best", delta_color="normal" if pinnacle_log_loss == best_value else "inverse")
        if np.isnan(pinnacle_open_log_loss):
            c4.metric("Pinnacle Opening", "N/A")
            st.caption("Pinnacle opening/closing odds were not fully available for all rows, so missing benchmarks are omitted.")
        else:
            c4.metric("Pinnacle Opening", f"{pinnacle_open_log_loss:.4f}", delta="the best" if pinnacle_open_log_loss == best_value else f"{open_delta:+.4f} vs best", delta_color="normal" if pinnacle_open_log_loss == best_value else "inverse")

        st.caption(f"Current winner on holdout data: {best_name} ({best_value:.4f} log loss)")
        
        fig2, ax2 = plt.subplots(figsize=(6, 2))
        sns.barplot(data=leaderboard_df, x='Log Loss', y='Competitor', hue='Competitor', palette='viridis', ax=ax2, legend=False)
        min_x = max(0.0, leaderboard_df['Log Loss'].min() - 0.03)
        max_x = leaderboard_df['Log Loss'].max() + 0.03
        ax2.set_xlim(min_x, max_x)
        ax2.set_xlabel("Out-of-Sample Log Loss (Lower is Better)")
        ax2.set_ylabel("")
        st.pyplot(fig2)
        plt.close(fig2)

    @st.fragment  # its controls redraw only this tab, not every chart on the page
    def reality_check():
        st.write("### AI Prediction vs. Reality")
        st.write("Even the best AI makes mistakes. These charts show classification outcomes and whether predicted probabilities are well calibrated.")
        show_complex_comparison = st.toggle("Compare Simple vs Complex Models", value=False)
        chart_mode = st.radio(
            "Diagnostic chart",
            ["Confusion Matrix", "Calibration Curve"],
            horizontal=True,
        )
        
        threshold = st.slider("Prediction threshold", min_value=0.30, max_value=0.70, value=0.45, step=0.01)
        preds = (simple_proba_test >= threshold).astype(int)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        if show_complex_comparison:
            complex_preds = (complex_proba_test >= threshold).astype(int)
            cm_complex = confusion_matrix(y_test, complex_preds, labels=[0, 1])

        if show_complex_comparison:
            st.caption(
                f"At threshold {threshold:.2f}: "
                f"Simple predicts {preds.sum()} home wins, "
                f"Complex predicts {complex_preds.sum()} home wins (out of {len(y_test)} matches)."
            )
        else:
            st.caption(
                f"At threshold {threshold:.2f}: "
                f"Simple predicts {preds.sum()} home wins out of {len(y_test)} matches."
            )

        metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
        metric_col1.metric(
            label="Total Hit Rate",
            value=f"{accuracy_score(y_test, preds):.3f}",
            help="Accuracy: Out of every game played, what percentage did the AI guess exactly right?",
        )
        metric_col2.metric(
            label="Trust in 'Win' Calls",
            value=f"{precision_score(y_test, preds, zero_division=0):.3f}",
            help="Precision: When the AI confidently predicted a Home Win, how often was it actually right? (High score = very few false alarms).",
        )
        metric_col3.metric(
            label="Actual Wins Caught",
            value=f"{recall_score(y_test, preds, zero_division=0):.3f}",
            help="Recall: Out of all the actual Home Wins that happened in reality, what percentage did the AI successfully sniff out?",
        )
        metric_col4.metric(
            label="Consistency Score",
            value=f"{f1_score(y_test, preds, zero_division=0):.3f}",
            help="F1 Score: A balanced grade that punishes the AI if it tries to cheat by just guessing 'Win' every single time.",
        )
        metric_col5.metric(
            label="Sorting Power",
            value=f"{roc_auc_score(y_test, simple_proba_test):.3f}",
            help="ROC AUC: If the AI gives Arsenal an 80% chance and Chelsea a 60% chance, how often is Arsenal actually the better bet? (0.500 is a coin-flip, 1.000 is perfect foresight).",
        )

        if show_complex_comparison:
            c_metric1, c_metric2, c_metric3, c_metric4, c_metric5 = st.columns(5)
            c_metric1.metric(
                label="Complex Hit Rate",
                value=f"{accuracy_score(y_test, complex_preds):.3f}",
            )
            c_metric2.metric(
                label="Complex Precision",
                value=f"{precision_score(y_test, complex_preds, zero_division=0):.3f}",
            )
            c_metric3.metric(
                label="Complex Recall",
                value=f"{recall_score(y_test, complex_preds, zero_division=0):.3f}",
            )
            c_metric4.metric(
                label="Complex F1",
                value=f"{f1_score(y_test, complex_preds, zero_division=0):.3f}",
            )
            c_metric5.metric(
                label="Complex ROC AUC",
                value=f"{roc_auc_score(y_test, complex_proba_test):.3f}",
            )
        
        labels = np.asarray([
            [f"Correctly Guessed\nNot a Win\n({cm[0,0]} games)", f"False Alarms\nExpected Win, but didn't\n({cm[0,1]} games)"],
            [f"Missed Upsets\nUnexpected Wins\n({cm[1,0]} games)", f"Correctly Guessed\nHome Wins\n({cm[1,1]} games)"]
        ])

        if chart_mode == "Confusion Matrix":
            if show_complex_comparison:
                labels_complex = np.asarray([
                    [f"Correctly Guessed\nNot a Win\n({cm_complex[0,0]} games)", f"False Alarms\nExpected Win, but didn't\n({cm_complex[0,1]} games)"],
                    [f"Missed Upsets\nUnexpected Wins\n({cm_complex[1,0]} games)", f"Correctly Guessed\nHome Wins\n({cm_complex[1,1]} games)"]
                ])
                fig3, (ax3, ax5) = plt.subplots(1, 2, figsize=(12, 4))
            else:
                fig3, ax3 = plt.subplots(1, 1, figsize=(7, 4))

            sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', ax=ax3, cbar=False,
                        xticklabels=['AI Said: Lose/Draw', 'AI Said: Win'],
                        yticklabels=['Reality: Lose/Draw', 'Reality: Win'])
            ax3.set_title('Simple AI Confusion Matrix', fontweight='bold')
            ax3.set_ylabel('')
            ax3.set_xlabel('')

            if show_complex_comparison:
                sns.heatmap(cm_complex, annot=labels_complex, fmt='', cmap='Greens', ax=ax5, cbar=False,
                            xticklabels=['AI Said: Lose/Draw', 'AI Said: Win'],
                            yticklabels=['Reality: Lose/Draw', 'Reality: Win'])
                ax5.set_title('Complex AI Confusion Matrix', fontweight='bold')
                ax5.set_ylabel('')
                ax5.set_xlabel('')

            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)
        else:
            fig3, ax4 = plt.subplots(1, 1, figsize=(7, 4))
            prob_true, prob_pred = calibration_curve(y_test, simple_proba_test, n_bins=8, strategy='quantile')
            ax4.plot(prob_pred, prob_true, marker='o', linewidth=2, label='Simple AI')
            if show_complex_comparison:
                complex_true, complex_pred = calibration_curve(y_test, complex_proba_test, n_bins=8, strategy='quantile')
                ax4.plot(complex_pred, complex_true, marker='s', linewidth=2, label='Complex AI')
            ax4.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
            ax4.set_title('Probability Calibration', fontweight='bold')
            ax4.set_xlabel('Predicted Win Probability')
            ax4.set_ylabel('Observed Win Frequency')
            ax4.set_xlim(0, 1)
            ax4.set_ylim(0, 1)
            ax4.legend(loc='best')
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)
        
        simple_brier = brier_score_loss(y_test, simple_proba_test)
        if chart_mode == "Confusion Matrix":
            st.info("**Takeaway:** Use the threshold slider to see how false alarms vs missed upsets change for each model.")
        elif show_complex_comparison:
            complex_brier = brier_score_loss(y_test, complex_proba_test)
            st.info(
                f"**Takeaway:** Lower Brier score means more reliable probabilities. "
                f"Simple AI: {simple_brier:.4f} | Complex AI: {complex_brier:.4f}."
            )
        else:
            st.info(f"**Takeaway:** The calibration curve shows whether your probabilities are trustworthy. Lower Brier score is better; current Simple AI Brier score is {simple_brier:.4f}.")

    with tab2:
        reality_check()

except Exception as e:
    st.error(f"Something went wrong: {e}")