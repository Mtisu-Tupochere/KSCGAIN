# Imputation RMSE under MAR and MNAR (Letter, Credit, News; MR = 0.2, 0.4, 0.6)
# KSCGAIN and GAIN values come from the main-experiment log of kscgain_final.py
# (mean test RMSE over five seeds on the same split and mask).

ksc_data_matrix = [
    # MAR
    ["Letter", "MAR", "KSCGAIN", 0.2, 0.1444],
    ["Letter", "MAR", "KSCGAIN", 0.4, 0.1472],
    ["Letter", "MAR", "KSCGAIN", 0.6, 0.1585],
    ["Credit", "MAR", "KSCGAIN", 0.2, 0.0940],
    ["Credit", "MAR", "KSCGAIN", 0.4, 0.1587],
    ["Credit", "MAR", "KSCGAIN", 0.6, 0.1554],
    ["News", "MAR", "KSCGAIN", 0.2, 0.2120],
    ["News", "MAR", "KSCGAIN", 0.4, 0.2264],
    ["News", "MAR", "KSCGAIN", 0.6, 0.2487],

    # MNAR
    ["Letter", "MNAR", "KSCGAIN", 0.2, 0.1695],
    ["Letter", "MNAR", "KSCGAIN", 0.4, 0.1877],
    ["Letter", "MNAR", "KSCGAIN", 0.6, 0.2039],
    ["Credit", "MNAR", "KSCGAIN", 0.2, 0.2203],
    ["Credit", "MNAR", "KSCGAIN", 0.4, 0.2263],
    ["Credit", "MNAR", "KSCGAIN", 0.6, 0.2432],
    ["News", "MNAR", "KSCGAIN", 0.2, 0.2816],
    ["News", "MNAR", "KSCGAIN", 0.4, 0.2990],
    ["News", "MNAR", "KSCGAIN", 0.6, 0.2967],
]

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Let's build the full dataset incorporating PCGAIN, MGAIN, TABCSDI, FCM-GAN, and the correctly mapped KSCGAIN
data = [
    # GAIN data (plain GAIN, same split, masks and seeds as KSCGAIN; from the main-experiment log)
    ["Letter", "MAR", "GAIN", 0.2, 0.1379], ["Letter", "MAR", "GAIN", 0.4, 0.1481], ["Letter", "MAR", "GAIN", 0.6, 0.1655],
    ["Letter", "MNAR", "GAIN", 0.2, 0.1714], ["Letter", "MNAR", "GAIN", 0.4, 0.1990], ["Letter", "MNAR", "GAIN", 0.6, 0.2165],
    ["Credit", "MAR", "GAIN", 0.2, 0.1194], ["Credit", "MAR", "GAIN", 0.4, 0.1677], ["Credit", "MAR", "GAIN", 0.6, 0.1731],
    ["Credit", "MNAR", "GAIN", 0.2, 0.2302], ["Credit", "MNAR", "GAIN", 0.4, 0.2350], ["Credit", "MNAR", "GAIN", 0.6, 0.2593],
    ["News", "MAR", "GAIN", 0.2, 0.2116], ["News", "MAR", "GAIN", 0.4, 0.2294], ["News", "MAR", "GAIN", 0.6, 0.2528],
    ["News", "MNAR", "GAIN", 0.2, 0.2820], ["News", "MNAR", "GAIN", 0.4, 0.3002], ["News", "MNAR", "GAIN", 0.6, 0.3020],

    # PCGAIN data
    ["Letter", "MAR", "PCGAIN", 0.2, 0.4698], ["Letter", "MAR", "PCGAIN", 0.4, 0.4633], ["Letter", "MAR", "PCGAIN", 0.6, 0.4576],
    ["Letter", "MNAR", "PCGAIN", 0.2, 0.6328], ["Letter", "MNAR", "PCGAIN", 0.4, 0.5056], ["Letter", "MNAR", "PCGAIN", 0.6, 0.5144],
    ["Credit", "MAR", "PCGAIN", 0.2, 0.2117], ["Credit", "MAR", "PCGAIN", 0.4, 0.2014], ["Credit", "MAR", "PCGAIN", 0.6, 0.1943],
    ["Credit", "MNAR", "PCGAIN", 0.2, 0.3883], ["Credit", "MNAR", "PCGAIN", 0.4, 0.3803], ["Credit", "MNAR", "PCGAIN", 0.6, 0.3468],
    ["News", "MAR", "PCGAIN", 0.2, 0.4414], ["News", "MAR", "PCGAIN", 0.4, 0.4401], ["News", "MAR", "PCGAIN", 0.6, 0.4394],
    ["News", "MNAR", "PCGAIN", 0.2, 0.6730], ["News", "MNAR", "PCGAIN", 0.4, 0.5569], ["News", "MNAR", "PCGAIN", 0.6, 0.4988],

    # MGAIN data
    ["Letter", "MAR", "MGAIN", 0.2, 0.1330], ["Letter", "MAR", "MGAIN", 0.4, 0.1306], ["Letter", "MAR", "MGAIN", 0.6, 0.1848],
    ["Letter", "MNAR", "MGAIN", 0.2, 0.1623], ["Letter", "MNAR", "MGAIN", 0.4, 0.1537], ["Letter", "MNAR", "MGAIN", 0.6, 0.1601],
    ["Credit", "MAR", "MGAIN", 0.2, 0.2077], ["Credit", "MAR", "MGAIN", 0.4, 0.2098], ["Credit", "MAR", "MGAIN", 0.6, 0.2483],
    ["Credit", "MNAR", "MGAIN", 0.2, 0.2356], ["Credit", "MNAR", "MGAIN", 0.4, 0.2031], ["Credit", "MNAR", "MGAIN", 0.6, 0.2581],
    ["News", "MAR", "MGAIN", 0.2, 0.2498], ["News", "MAR", "MGAIN", 0.4, 0.2385], ["News", "MAR", "MGAIN", 0.6, 0.2710],
    ["News", "MNAR", "MGAIN", 0.2, 0.3934], ["News", "MNAR", "MGAIN", 0.4, 0.3345], ["News", "MNAR", "MGAIN", 0.6, 0.2829],

    # TABCSDI data
    ["Letter", "MAR", "TABCSDI", 0.2, 0.1798], ["Letter", "MAR", "TABCSDI", 0.4, 0.1887], ["Letter", "MAR", "TABCSDI", 0.6, 0.2092],
    ["Letter", "MNAR", "TABCSDI", 0.2, 0.2190], ["Letter", "MNAR", "TABCSDI", 0.4, 0.2285], ["Letter", "MNAR", "TABCSDI", 0.6, 0.2511],
    ["Credit", "MAR", "TABCSDI", 0.2, 0.1819], ["Credit", "MAR", "TABCSDI", 0.4, 0.1846], ["Credit", "MAR", "TABCSDI", 0.6, 0.1880],
    ["Credit", "MNAR", "TABCSDI", 0.2, 0.2053], ["Credit", "MNAR", "TABCSDI", 0.4, 0.1989], ["Credit", "MNAR", "TABCSDI", 0.6, 0.1974],

    # FCM-GAN data
    ["Letter", "MAR", "FCM-GAN", 0.2, 0.1669], ["Letter", "MAR", "FCM-GAN", 0.4, 0.1447], ["Letter", "MAR", "FCM-GAN", 0.6, 0.1930],
    ["Letter", "MNAR", "FCM-GAN", 0.2, 0.1859], ["Letter", "MNAR", "FCM-GAN", 0.4, 0.1827], ["Letter", "MNAR", "FCM-GAN", 0.6, 0.2083],
    ["Credit", "MAR", "FCM-GAN", 0.2, 0.1799], ["Credit", "MAR", "FCM-GAN", 0.4, 0.1811], ["Credit", "MAR", "FCM-GAN", 0.6, 0.1882],
    ["Credit", "MNAR", "FCM-GAN", 0.2, 0.2266], ["Credit", "MNAR", "FCM-GAN", 0.4, 0.2613], ["Credit", "MNAR", "FCM-GAN", 0.6, 0.2613],
    ["News", "MAR", "FCM-GAN", 0.2, 0.3143], ["News", "MAR", "FCM-GAN", 0.4, 0.3285], ["News", "MAR", "FCM-GAN", 0.6, 0.3420],
    ["News", "MNAR", "FCM-GAN", 0.2, 0.2315], ["News", "MNAR", "FCM-GAN", 0.4, 0.2417], ["News", "MNAR", "FCM-GAN", 0.6, 0.3417],
]

# Add KSCGAIN data
for row in ksc_data_matrix:
    data.append(row)

df = pd.DataFrame(data, columns=["DATASET", "MASK", "Model", "MR", "RMSE"])
df["MR_str"] = df["MR"].astype(str)

plt.rcParams.update({
    'font.weight': 'bold',
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'figure.titleweight': 'bold'
})

custom_palette = {
    "GAIN": "#7f7f7f",
    "PCGAIN": "#1f77b4",
    "MGAIN": "#ff7f0e",
    "KSCGAIN": "#2ca02c",
    "TABCSDI": "#d62728",
    "FCM-GAN": "#9467bd"
}

HUE_ORDER = ["GAIN", "PCGAIN", "MGAIN", "FCM-GAN", "TABCSDI", "KSCGAIN"]

def generate_vector_bold_chart(mask_type, filename_pdf, filename_png):
    df_sub = df[df["MASK"] == mask_type]

    g = sns.FacetGrid(df_sub, col="DATASET", height=4, aspect=1.2)
    g.map_dataframe(
        sns.barplot, x="MR_str", y="RMSE", hue="Model", hue_order=HUE_ORDER,
        order=["0.2", "0.4", "0.6"], palette=custom_palette, edgecolor='black', linewidth=1.0
    )

    g.set_axis_labels("Missing Rate (MR)", "RMSE", fontdict={'weight': 'bold', 'size': 12})
    g.set_titles(col_template="{col_name} Dataset", fontdict={'weight': 'bold', 'size': 13})

    g.add_legend(title="Model", prop={'weight': 'bold', 'size': 11})
    if g._legend is not None:
        g._legend.get_title().set_weight('bold')
        g._legend.get_title().set_fontsize(12)

    for ax in g.axes.flat:
        ax.set_xlabel(ax.get_xlabel(), weight='bold', fontsize=12)
        ax.set_ylabel(ax.get_ylabel(), weight='bold', fontsize=12)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_weight('bold')
            label.set_fontsize(11)

    g.figure.suptitle(f"Imputation RMSE under {mask_type} Mechanism", fontsize=15, weight='bold', y=1.06)
    g.savefig(filename_pdf, format='pdf', bbox_inches='tight', dpi=300)
    g.savefig(filename_png, format='png', bbox_inches='tight', dpi=300)
    plt.show()
    plt.close()

generate_vector_bold_chart("MAR", "Imputation_RMSE_MAR.pdf", "Imputation_RMSE_MAR.png")
generate_vector_bold_chart("MNAR", "Imputation_RMSE_MNAR.pdf", "Imputation_RMSE_MNAR.png")
print("Charts generated.")

# Rank check for the text: position of KSCGAIN in every setting (1 = lowest RMSE)
for mask_type in ["MAR", "MNAR"]:
    print(f"\n{mask_type}")
    for (ds, mr), g in df[df["MASK"] == mask_type].groupby(["DATASET", "MR"]):
        g = g.sort_values("RMSE")
        rank = list(g["Model"]).index("KSCGAIN") + 1
        print(f"  {ds:7s} MR {mr}: KSCGAIN rank {rank}, best = {g.iloc[0]['Model']} ({g.iloc[0]['RMSE']:.4f})")