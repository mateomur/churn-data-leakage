import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# ── Palette (same as post 7) ──────────────────────────────────────────────────
MINT    = "#84dcc6"
LMINT   = "#a5ffd6"
SALMON  = "#ffa69e"
CORAL   = "#ff686b"
DARK    = "#2d4a45"
MUTED   = "#6b8a85"
BG      = "#ffffff"
CREAM   = "#f0fdf9"

# ── Shared style ──────────────────────────────────────────────────────────────
TITLE_SIZE = 17
LABEL_SIZE = 13
TICK_SIZE  = 11
ANNOT_SIZE = 11
FIG_W, FIG_H = 10, 6

def base_fig():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), facecolor=BG)
    ax.set_facecolor(BG)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('#cccccc')
    ax.tick_params(colors=MUTED, labelsize=TICK_SIZE)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_color(MUTED)
    return fig, ax

# ── Synthetic data ────────────────────────────────────────────────────────────
np.random.seed(42)
n = 1000

# Legitimate features
tenure_months      = np.random.randint(1, 60, n)
monthly_charge     = np.random.uniform(20, 100, n)
num_products       = np.random.randint(1, 5, n)
login_frequency    = np.random.poisson(8, n)

# True churn probability based on legitimate features only
churn_score = (
    -0.03 * tenure_months
    + 0.01 * monthly_charge
    - 0.2  * num_products
    - 0.05 * login_frequency
)
churn_prob = 1 / (1 + np.exp(-churn_score))
churn = (np.random.rand(n) < churn_prob).astype(int)

# Leaky feature: support tickets opened AFTER churn decision
# Churners have more tickets because they're already leaving
support_tickets_leaky = np.where(
    churn == 1,
    np.random.poisson(6, n),   # churners: many tickets
    np.random.poisson(1, n)    # non-churners: few tickets
)

# ── Feature sets ──────────────────────────────────────────────────────────────
features_legit = ['Tenure (months)', 'Monthly charge', 'Num products', 'Login frequency']
features_leaky = features_legit + ['Support tickets']

X_legit = np.column_stack([tenure_months, monthly_charge, num_products, login_frequency])
X_leaky = np.column_stack([tenure_months, monthly_charge, num_products, login_frequency,
                           support_tickets_leaky])

X_train_l, X_test_l, y_train, y_test = train_test_split(X_leaky, churn, test_size=0.3, random_state=42)
X_train_c, X_test_c, _, _            = train_test_split(X_legit, churn, test_size=0.3, random_state=42)

# ── Train models ──────────────────────────────────────────────────────────────
rf_leaky = RandomForestClassifier(n_estimators=100, random_state=42)
rf_leaky.fit(X_train_l, y_train)

rf_clean = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clean.fit(X_train_c, y_train)

# ROC curves
fpr_l, tpr_l, _ = roc_curve(y_test, rf_leaky.predict_proba(X_test_l)[:, 1])
fpr_c, tpr_c, _ = roc_curve(y_test, rf_clean.predict_proba(X_test_c)[:, 1])
auc_l = auc(fpr_l, tpr_l)
auc_c = auc(fpr_c, tpr_c)

# Feature importances
imp_leaky = rf_leaky.feature_importances_
imp_clean = rf_clean.feature_importances_

# ═══════════════════════════════════════════════════════════════════════════════
# PNG 1 — Model WITH leakage
# ═══════════════════════════════════════════════════════════════════════════════
fig1 = plt.figure(figsize=(FIG_W, FIG_H), facecolor=BG)
gs   = gridspec.GridSpec(1, 2, figure=fig1, wspace=0.38)

# — ROC curve —
ax_roc = fig1.add_subplot(gs[0])
ax_roc.set_facecolor(BG)
for spine in ['top', 'right']:
    ax_roc.spines[spine].set_visible(False)
for spine in ['left', 'bottom']:
    ax_roc.spines[spine].set_color('#cccccc')

ax_roc.plot(fpr_l, tpr_l, color=CORAL, linewidth=2.5, label=f'AUC = {auc_l:.2f}')
ax_roc.plot([0, 1], [0, 1], color='#cccccc', linewidth=1.2, linestyle='--')
ax_roc.fill_between(fpr_l, tpr_l, alpha=0.08, color=CORAL)
ax_roc.set_xlabel('False Positive Rate', fontsize=LABEL_SIZE - 1, color=MUTED, labelpad=6)
ax_roc.set_ylabel('True Positive Rate', fontsize=LABEL_SIZE - 1, color=MUTED, labelpad=6)
ax_roc.set_title('ROC Curve', fontsize=LABEL_SIZE, fontweight='bold', color=DARK, pad=10)
ax_roc.tick_params(colors=MUTED, labelsize=TICK_SIZE - 1)
legend = ax_roc.legend(fontsize=ANNOT_SIZE, frameon=True, edgecolor=MINT, framealpha=0.95)
for t in legend.get_texts(): t.set_color(DARK)

ax_roc.text(0.55, 0.18, '← Too good\n   to be true',
            fontsize=ANNOT_SIZE, color=CORAL, fontweight='bold',
            transform=ax_roc.transAxes)

# — Feature importance —
ax_fi = fig1.add_subplot(gs[1])
ax_fi.set_facecolor(BG)
for spine in ['top', 'right']:
    ax_fi.spines[spine].set_visible(False)
for spine in ['left', 'bottom']:
    ax_fi.spines[spine].set_color('#cccccc')

sorted_idx = np.argsort(imp_leaky)
colors_bar = [CORAL if features_leaky[i] == 'Support tickets' else MINT for i in sorted_idx]
bars = ax_fi.barh(
    [features_leaky[i] for i in sorted_idx],
    imp_leaky[sorted_idx],
    color=colors_bar, edgecolor=BG, linewidth=0.4
)
ax_fi.set_xlabel('Importance', fontsize=LABEL_SIZE - 1, color=MUTED, labelpad=6)
ax_fi.set_title('Feature Importance', fontsize=LABEL_SIZE, fontweight='bold', color=DARK, pad=10)
ax_fi.tick_params(colors=MUTED, labelsize=TICK_SIZE - 1)

# Annotate leaky feature
leaky_val = imp_leaky[features_leaky.index('Support tickets')]
ax_fi.annotate('Leaky\nfeature',
               xy=(leaky_val, len(features_leaky) - 1),
               xytext=(leaky_val - 0.18, len(features_leaky) - 1.6),
               fontsize=ANNOT_SIZE - 1, color=CORAL, fontweight='bold',
               arrowprops=dict(arrowstyle='->', color=CORAL, lw=1.5))

fig1.suptitle('Churn Model WITH Data Leakage',
              fontsize=TITLE_SIZE, fontweight='bold', color=DARK, y=1.01)

fig1.tight_layout(pad=1.8)
fig1.savefig('png1_model_with_leakage.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig1)
print("✓ png1_model_with_leakage.png saved")

# ═══════════════════════════════════════════════════════════════════════════════
# PNG 2 — Model WITHOUT leakage
# ═══════════════════════════════════════════════════════════════════════════════
fig2 = plt.figure(figsize=(FIG_W, FIG_H), facecolor=BG)
gs2  = gridspec.GridSpec(1, 2, figure=fig2, wspace=0.38)

# — ROC curve —
ax_roc2 = fig2.add_subplot(gs2[0])
ax_roc2.set_facecolor(BG)
for spine in ['top', 'right']:
    ax_roc2.spines[spine].set_visible(False)
for spine in ['left', 'bottom']:
    ax_roc2.spines[spine].set_color('#cccccc')

ax_roc2.plot(fpr_c, tpr_c, color=MINT, linewidth=2.5, label=f'AUC = {auc_c:.2f}')
ax_roc2.plot([0, 1], [0, 1], color='#cccccc', linewidth=1.2, linestyle='--')
ax_roc2.fill_between(fpr_c, tpr_c, alpha=0.12, color=MINT)
ax_roc2.set_xlabel('False Positive Rate', fontsize=LABEL_SIZE - 1, color=MUTED, labelpad=6)
ax_roc2.set_ylabel('True Positive Rate', fontsize=LABEL_SIZE - 1, color=MUTED, labelpad=6)
ax_roc2.set_title('ROC Curve', fontsize=LABEL_SIZE, fontweight='bold', color=DARK, pad=10)
ax_roc2.tick_params(colors=MUTED, labelsize=TICK_SIZE - 1)
legend2 = ax_roc2.legend(fontsize=ANNOT_SIZE, frameon=True, edgecolor=MINT, framealpha=0.95)
for t in legend2.get_texts(): t.set_color(DARK)

ax_roc2.text(0.38, 0.18, '← Honest\n   performance',
             fontsize=ANNOT_SIZE, color=DARK, fontweight='bold',
             transform=ax_roc2.transAxes)

# — Feature importance —
ax_fi2 = fig2.add_subplot(gs2[1])
ax_fi2.set_facecolor(BG)
for spine in ['top', 'right']:
    ax_fi2.spines[spine].set_visible(False)
for spine in ['left', 'bottom']:
    ax_fi2.spines[spine].set_color('#cccccc')

sorted_idx2 = np.argsort(imp_clean)
ax_fi2.barh(
    [features_legit[i] for i in sorted_idx2],
    imp_clean[sorted_idx2],
    color=MINT, edgecolor=BG, linewidth=0.4
)
ax_fi2.set_xlabel('Importance', fontsize=LABEL_SIZE - 1, color=MUTED, labelpad=6)
ax_fi2.set_title('Feature Importance', fontsize=LABEL_SIZE, fontweight='bold', color=DARK, pad=10)
ax_fi2.tick_params(colors=MUTED, labelsize=TICK_SIZE - 1)

fig2.suptitle('Churn Model WITHOUT Data Leakage',
              fontsize=TITLE_SIZE, fontweight='bold', color=DARK, y=1.01)

fig2.tight_layout(pad=1.8)
fig2.savefig('png2_model_without_leakage.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig2)
print("✓ png2_model_without_leakage.png saved")
