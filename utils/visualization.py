"""Graphiques Plotly centralisés, harmonisés avec l'identité visuelle OliveTrace."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from utils.config import (BLANC, FEATURES, GRIS, OLIVE, OLIVE_DARK, OR, REGION_COLORS, REGIONS, ROUGE, SAUGE,
                          SEQUENCE, TEXTE, ZONE_COLORS, ZONE_COORDS, ZONES, feature_label, region_label, zone_label)

# ----------------------------------------------------------------------------- thème
pio.templates["olivetrace"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", color=TEXTE, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=SEQUENCE,
    xaxis=dict(gridcolor="#E9E4D6", zerolinecolor="#DDD7C6", linecolor="#DDD7C6", title=dict(font=dict(color=GRIS))),
    yaxis=dict(gridcolor="#E9E4D6", zerolinecolor="#DDD7C6", linecolor="#DDD7C6", title=dict(font=dict(color=GRIS))),
    legend=dict(bgcolor="rgba(0,0,0,0)", title=dict(text="")),
    hoverlabel=dict(bgcolor=BLANC, font=dict(color=TEXTE, family="Inter, sans-serif"), bordercolor="#DDD7C6"),
    margin=dict(l=10, r=10, t=48, b=10),
    title=dict(font=dict(size=15, color=OLIVE_DARK), x=0, xanchor="left"),
))
pio.templates.default = "plotly_white+olivetrace"
CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
          "toImageButtonOptions": {"format": "png", "scale": 2}}

LIB_REGION = {r: region_label(r) for r in REGIONS}
LIB_ZONE = {z: zone_label(z) for z in ZONES}
COUL_REGION_FR = {region_label(r): c for r, c in REGION_COLORS.items()}
COUL_ZONE_FR = {zone_label(z): c for z, c in ZONE_COLORS.items()}
ORDRE_REGION_FR = [region_label(r) for r in REGIONS]
ORDRE_ZONE_FR = [zone_label(z) for z in ZONES]


def with_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les libellés français des régions et zones pour l'affichage."""
    d = df.copy()
    d["Région"] = d["region"].map(region_label)
    d["Zone"] = d["area"].map(zone_label)
    return d


def _couleurs(groupe):
    return (COUL_REGION_FR, ORDRE_REGION_FR) if groupe == "Région" else (COUL_ZONE_FR, ORDRE_ZONE_FR)


def finish(fig, titre=None, hauteur=None, legende_bas=False):
    if titre:
        fig.update_layout(title=dict(text=titre))
    if hauteur:
        fig.update_layout(height=hauteur)
    if legende_bas:
        fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"))
    return fig


# ----------------------------------------------------------------------------- tableau de bord
def zones_map(df):
    z = df.groupby(["area", "region"]).size().reset_index(name="Échantillons")
    z["Zone"] = z["area"].map(zone_label)
    z["Région"] = z["region"].map(region_label)
    z["lat"] = z["area"].map(lambda a: ZONE_COORDS[a][0])
    z["lon"] = z["area"].map(lambda a: ZONE_COORDS[a][1])
    fig = px.scatter_geo(z, lat="lat", lon="lon", size="Échantillons", color="Région", hover_name="Zone",
                         hover_data={"Échantillons": True, "lat": False, "lon": False, "Région": True},
                         color_discrete_map=COUL_REGION_FR, size_max=42, text="Zone",
                         category_orders={"Région": ORDRE_REGION_FR})
    fig.update_traces(textposition="top center", textfont=dict(size=10, color=TEXTE),
                      marker=dict(line=dict(width=1, color=BLANC), opacity=0.9))
    fig.update_geos(scope="europe", resolution=50, showcountries=True, countrycolor="#CFC8B4",
                    showland=True, landcolor="#EFEADB", showocean=True, oceancolor="#E3ECEE", showlakes=False,
                    showframe=False, lataxis_range=[36.4, 46.6], lonaxis_range=[6.4, 19.0], bgcolor="rgba(0,0,0,0)")
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=0.02, x=0.02))
    return finish(fig, "Provenance des échantillons (positions indicatives des zones)")


def samples_by_zone(df):
    d = with_labels(df).groupby(["Zone", "Région"]).size().reset_index(name="Échantillons").sort_values("Échantillons")
    fig = px.bar(d, x="Échantillons", y="Zone", color="Région", orientation="h", text="Échantillons",
                 color_discrete_map=COUL_REGION_FR, category_orders={"Région": ORDRE_REGION_FR})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(yaxis_title="", xaxis_title="Nombre d'échantillons")
    return finish(fig, "Répartition des échantillons par zone", legende_bas=True)


def region_profiles(df, variables=None):
    variables = variables or ["palmitic", "palmitoleic", "linoleic", "eicosenoic", "arachidic", "linolenic"]
    m = df.groupby("region")[variables].mean().reindex(REGIONS)
    rel = (m / df[variables].mean() - 1) * 100
    long = rel.reset_index().melt(id_vars="region", var_name="acide", value_name="Écart à la moyenne (%)")
    long["Région"] = long["region"].map(region_label)
    long["Acide"] = long["acide"].map(lambda a: feature_label(a).replace("Acide ", ""))
    fig = px.bar(long, x="Acide", y="Écart à la moyenne (%)", color="Région", barmode="group",
                 color_discrete_map=COUL_REGION_FR, category_orders={"Région": ORDRE_REGION_FR})
    fig.add_hline(y=0, line_color="#BDB6A0")
    fig.update_layout(xaxis_title="")
    return finish(fig, "Comparaison des régions : écart à la composition moyenne", legende_bas=True)


def mean_composition(df):
    m = df[FEATURES].mean().sort_values(ascending=False)
    principaux = m[m >= 2]
    autres = m[m < 2].sum()
    noms = [feature_label(f).replace("Acide ", "").capitalize() for f in principaux.index] + ["Acides mineurs (5)"]
    valeurs = list(principaux.values) + [autres]
    fig = go.Figure(go.Pie(labels=noms, values=valeurs, hole=0.62, sort=False,
                           marker=dict(colors=[OLIVE, SAUGE, OR, "#5B7F95", "#C9D1B0"], line=dict(color=BLANC, width=2)),
                           textinfo="percent", hovertemplate="%{label} : %{value:.2f} %<extra></extra>"))
    fig.update_layout(annotations=[dict(text="Composition<br>moyenne", showarrow=False, font=dict(size=13, color=GRIS))])
    return finish(fig, "Composition moyenne d'une huile", legende_bas=True)


# ----------------------------------------------------------------------------- exploration
def histogram(df, variable, groupe="Région"):
    d = with_labels(df)
    coul, ordre = _couleurs(groupe)
    fig = px.histogram(d, x=variable, color=groupe, nbins=40, barmode="overlay", opacity=0.75, marginal="box",
                       color_discrete_map=coul, category_orders={groupe: ordre})
    fig.update_layout(xaxis_title=f"{feature_label(variable)} (%)", yaxis_title="Échantillons")
    return finish(fig, f"Distribution — {feature_label(variable)}", legende_bas=True)


def boxplot(df, variable, groupe="Région", points=False):
    d = with_labels(df)
    coul, ordre = _couleurs(groupe)
    fig = px.box(d, x=groupe, y=variable, color=groupe, color_discrete_map=coul, category_orders={groupe: ordre},
                 points="all" if points else "outliers", hover_data=["echantillon", "Zone"])
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=f"{feature_label(variable)} (%)")
    return finish(fig, f"{feature_label(variable)} par {groupe.lower()}")


def correlation_heatmap(df, methode="pearson"):
    c = df[FEATURES].corr(method=methode)
    noms = [feature_label(f).replace("Acide ", "") for f in FEATURES]
    masque = np.triu(np.ones_like(c, dtype=bool), k=1)
    z = c.mask(masque).values
    texte = [["" if np.isnan(v) else f"{v:.2f}" for v in ligne] for ligne in z]
    fig = go.Figure(go.Heatmap(z=z, x=noms, y=noms, zmin=-1, zmax=1, text=texte, texttemplate="%{text}",
                               colorscale=[[0, "#5B7F95"], [0.5, "#F7F4EC"], [1, OLIVE]],
                               hovertemplate="%{y} / %{x} : %{z:.2f}<extra></extra>", colorbar=dict(title="r")))
    fig.update_layout(yaxis=dict(autorange="reversed"))
    titre = "Pearson" if methode == "pearson" else "Spearman"
    return finish(fig, f"Matrice de corrélation ({titre})")


def scatter(df, x, y, groupe="Région"):
    d = with_labels(df)
    coul, ordre = _couleurs(groupe)
    fig = px.scatter(d, x=x, y=y, color=groupe, color_discrete_map=coul, category_orders={groupe: ordre},
                     hover_data=["echantillon", "Région", "Zone"], opacity=0.85)
    fig.update_traces(marker=dict(size=8, line=dict(width=0.6, color=BLANC)))
    fig.update_layout(xaxis_title=f"{feature_label(x)} (%)", yaxis_title=f"{feature_label(y)} (%)")
    return finish(fig, f"{feature_label(y)} en fonction de {feature_label(x).lower()}")


def scatter3d(df, x, y, z, groupe="Région"):
    d = with_labels(df)
    coul, ordre = _couleurs(groupe)
    fig = px.scatter_3d(d, x=x, y=y, z=z, color=groupe, color_discrete_map=coul, category_orders={groupe: ordre},
                        hover_data=["echantillon"], opacity=0.85)
    fig.update_traces(marker=dict(size=3.5))
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0),
                      scene=dict(xaxis_title=feature_label(x), yaxis_title=feature_label(y), zaxis_title=feature_label(z)))
    return finish(fig, "Vue en trois dimensions")


def group_profiles_radar(df, groupe="region", valeurs=None, nom_valeurs="Échantillon analysé"):
    moy, ect = df[FEATURES].mean(), df[FEATURES].std()
    etiquettes = [feature_label(f).replace("Acide ", "") for f in FEATURES]
    fig = go.Figure()
    if groupe == "region":
        groupes, couleurs, lib = REGIONS, REGION_COLORS, region_label
    else:
        groupes, couleurs, lib = ZONES, ZONE_COLORS, zone_label
    for g in groupes:
        if g not in df[groupe].values:
            continue
        v = ((df.loc[df[groupe] == g, FEATURES].mean() - moy) / ect).tolist()
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=etiquettes + etiquettes[:1], name=lib(g), fill="toself",
                                      line=dict(color=couleurs[g], width=2), opacity=0.55))
    if valeurs is not None:
        v = ((pd.Series(valeurs)[FEATURES] - moy) / ect).tolist()
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=etiquettes + etiquettes[:1], name=nom_valeurs,
                                      line=dict(color=ROUGE, width=3, dash="dot")))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor="#E2DCCB", showticklabels=True),
                                 angularaxis=dict(gridcolor="#E2DCCB")),
                      margin=dict(l=40, r=40, t=50, b=30))
    return finish(fig, "Profil chimique (écart à la moyenne, en écarts-types)", legende_bas=True)


def parallel_coordinates(df):
    d = df.copy()
    d["code"] = d["region"].map({r: i for i, r in enumerate(REGIONS)})
    dims = [dict(label=feature_label(f).replace("Acide ", ""), values=d[f]) for f in FEATURES]
    echelle = [[0, REGION_COLORS[REGIONS[0]]], [0.5, REGION_COLORS[REGIONS[1]]], [1, REGION_COLORS[REGIONS[2]]]]
    fig = go.Figure(go.Parcoords(line=dict(color=d["code"], colorscale=echelle, cmin=0, cmax=2,
                                           showscale=True, colorbar=dict(tickvals=[0, 1, 2], ticktext=ORDRE_REGION_FR)),
                                 dimensions=dims))
    fig.update_layout(margin=dict(l=60, r=60, t=60, b=30))
    return finish(fig, "Coordonnées parallèles (glisser sur un axe pour filtrer)")


# ----------------------------------------------------------------------------- qualité
def quality_bars(qualite):
    long = qualite.melt(id_vars="Variable", value_vars=["Manquantes (%)", "Négatives (%)", "Nulles (0 %) (%)",
                                                        "Aberrantes (IQR) (%)"], var_name="Contrôle", value_name="%")
    long["Contrôle"] = long["Contrôle"].str.replace(" (%)", "", regex=False)
    long["Variable"] = long["Variable"].str.replace("Acide ", "")
    fig = px.bar(long, x="Variable", y="%", color="Contrôle", barmode="group",
                 color_discrete_map={"Manquantes": GRIS, "Négatives": ROUGE, "Nulles (0 %)": OR, "Aberrantes (IQR)": SAUGE})
    fig.update_layout(yaxis_title="% des échantillons", xaxis_title="")
    return finish(fig, "Anomalies détectées par variable", legende_bas=True)


def sum_histogram(df):
    s = df[FEATURES].sum(axis=1)
    fig = go.Figure(go.Histogram(x=s, nbinsx=35, marker=dict(color=SAUGE, line=dict(color=BLANC, width=0.5)),
                                 hovertemplate="%{x:.2f} % : %{y} échantillons<extra></extra>"))
    fig.add_vline(x=100, line_dash="dash", line_color=OLIVE_DARK, annotation_text="100 %")
    fig.update_layout(xaxis_title="Somme des 8 acides gras (%)", yaxis_title="Échantillons", showlegend=False)
    return finish(fig, "Cohérence des pourcentages")


def outliers_strip(df, variable, masque):
    d = with_labels(df)
    d["Statut"] = np.where(masque, "Valeur aberrante", "Valeur normale")
    fig = px.strip(d, x="Zone", y=variable, color="Statut", category_orders={"Zone": ORDRE_ZONE_FR},
                   color_discrete_map={"Valeur normale": SAUGE, "Valeur aberrante": ROUGE},
                   hover_data=["echantillon", "Région"])
    fig.update_layout(xaxis_title="", yaxis_title=f"{feature_label(variable)} (%)")
    return finish(fig, f"Valeurs aberrantes — {feature_label(variable)}", legende_bas=True)


# ----------------------------------------------------------------------------- statistiques
def effect_size_bars(eta):
    long = eta.reset_index().rename(columns={"index": "Variable"}).melt(id_vars="Variable", var_name="Niveau",
                                                                       value_name="η²")
    long["Variable"] = long["Variable"].str.replace("Acide ", "")
    ordre = eta.sort_values("Région").index.str.replace("Acide ", "").tolist()
    fig = px.bar(long, x="η²", y="Variable", color="Niveau", barmode="group", orientation="h", text="η²",
                 color_discrete_map={"Région": OLIVE, "Zone": OR}, category_orders={"Variable": ordre})
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    fig.add_vline(x=0.14, line_dash="dot", line_color=GRIS, annotation_text="effet fort")
    fig.update_layout(xaxis_range=[0, 1.08], yaxis_title="")
    return finish(fig, "Pouvoir discriminant de chaque acide gras (η²)", legende_bas=True)


# ----------------------------------------------------------------------------- PCA
def scree(variance):
    v = np.array(variance) * 100
    noms = [f"CP{i}" for i in range(1, len(v) + 1)]
    fig = go.Figure()
    fig.add_bar(x=noms, y=v, name="Par composante", marker_color=SAUGE, text=[f"{x:.1f}" for x in v],
                textposition="outside")
    fig.add_scatter(x=noms, y=np.cumsum(v), name="Cumulée", mode="lines+markers", line=dict(color=OLIVE_DARK, width=3))
    fig.add_hline(y=90, line_dash="dot", line_color=OR, annotation_text="90 %")
    fig.update_layout(yaxis_title="Variance expliquée (%)", yaxis_range=[0, 105])
    return finish(fig, "Variance expliquée par composante", legende_bas=True)


def pca_individuals(coords, df, cx=0, cy=1, groupe="Région", variance=None, nouveaux=None, ellipses=False):
    d = with_labels(df)
    d["x"], d["y"] = coords[:, cx], coords[:, cy]
    coul, ordre = _couleurs(groupe)
    fig = px.scatter(d, x="x", y="y", color=groupe, color_discrete_map=coul, category_orders={groupe: ordre},
                     hover_data={"echantillon": True, "Région": True, "Zone": True, "x": False, "y": False}, opacity=0.75)
    fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color=BLANC)))
    if ellipses:
        for g in ordre:
            pts = d.loc[d[groupe] == g, ["x", "y"]].values
            if len(pts) < 3:
                continue
            m, cov = pts.mean(axis=0), np.cov(pts.T)
            valp, vecp = np.linalg.eigh(cov)
            t = np.linspace(0, 2 * np.pi, 100)
            cercle = np.stack([np.cos(t), np.sin(t)])
            ell = (vecp @ np.diag(np.sqrt(valp * 5.991)) @ cercle).T + m
            fig.add_scatter(x=ell[:, 0], y=ell[:, 1], mode="lines", line=dict(color=coul[g], width=1.5, dash="dash"),
                            showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=[m[0]], y=[m[1]], mode="markers", marker=dict(symbol="x", size=11, color=coul[g]),
                            showlegend=False, hovertemplate=f"Centre : {g}<extra></extra>")
    if nouveaux is not None:
        fig.add_scatter(x=nouveaux[:, cx], y=nouveaux[:, cy], mode="markers", name="Échantillon(s) analysé(s)",
                        marker=dict(symbol="star", size=20, color=ROUGE, line=dict(width=1.5, color=OLIVE_DARK)))
    vx = f" ({variance[cx] * 100:.1f} %)" if variance is not None else ""
    vy = f" ({variance[cy] * 100:.1f} %)" if variance is not None else ""
    fig.update_layout(xaxis_title=f"CP{cx + 1}{vx}", yaxis_title=f"CP{cy + 1}{vy}")
    return finish(fig, "Projection des échantillons", legende_bas=True)


def correlation_circle(pca_pipeline, X, cx=0, cy=1, variance=None):
    scores = pca_pipeline.transform(X)
    Xs = pca_pipeline.named_steps["preprocessing"].transform(X)
    cor = np.array([[np.corrcoef(Xs[:, j], scores[:, k])[0, 1] for k in (cx, cy)] for j in range(Xs.shape[1])])
    fig = go.Figure()
    t = np.linspace(0, 2 * np.pi, 200)
    fig.add_scatter(x=np.cos(t), y=np.sin(t), mode="lines", line=dict(color="#BDB6A0", width=1.5), hoverinfo="skip",
                    showlegend=False)
    fig.add_scatter(x=0.5 * np.cos(t), y=0.5 * np.sin(t), mode="lines", line=dict(color="#E2DCCB", width=1, dash="dot"),
                    hoverinfo="skip", showlegend=False)
    for j, f in enumerate(FEATURES):
        x, y = cor[j]
        fig.add_annotation(x=x, y=y, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor=OLIVE, text="")
        fig.add_annotation(x=x * 1.13, y=y * 1.13, text=feature_label(f).replace("Acide ", ""), showarrow=False,
                           font=dict(size=11, color=OLIVE_DARK))
    vx = f" ({variance[cx] * 100:.1f} %)" if variance is not None else ""
    vy = f" ({variance[cy] * 100:.1f} %)" if variance is not None else ""
    fig.update_layout(xaxis=dict(range=[-1.25, 1.25], zeroline=True, title=f"CP{cx + 1}{vx}"),
                      yaxis=dict(range=[-1.25, 1.25], zeroline=True, title=f"CP{cy + 1}{vy}", scaleanchor="x", scaleratio=1))
    return finish(fig, "Cercle des corrélations")


def biplot(coords, df, pca_pipeline, cx=0, cy=1, variance=None, groupe="Région"):
    fig = pca_individuals(coords, df, cx, cy, groupe, variance)
    comp = pca_pipeline.named_steps["pca"].components_
    echelle = np.abs(coords[:, [cx, cy]]).max() * 0.85
    for j, f in enumerate(FEATURES):
        x, y = comp[cx, j] * echelle, comp[cy, j] * echelle
        fig.add_annotation(x=x, y=y, ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=2, arrowwidth=2, arrowcolor=OLIVE_DARK, text="")
        fig.add_annotation(x=x * 1.12, y=y * 1.12, text=f"<b>{feature_label(f).replace('Acide ', '')}</b>",
                           showarrow=False, font=dict(size=11, color=OLIVE_DARK), bgcolor="rgba(255,253,248,0.8)")
    return finish(fig, "Biplot : échantillons et variables")


def pca_3d(coords, df, groupe="Zone"):
    d = with_labels(df)
    d["CP1"], d["CP2"], d["CP3"] = coords[:, 0], coords[:, 1], coords[:, 2]
    coul, ordre = _couleurs(groupe)
    fig = px.scatter_3d(d, x="CP1", y="CP2", z="CP3", color=groupe, color_discrete_map=coul,
                        category_orders={groupe: ordre}, hover_data=["echantillon"], opacity=0.85)
    fig.update_traces(marker=dict(size=3.5))
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    return finish(fig, "Projection sur les trois premières composantes")


def pca_group_boxes(coords, df, composante=0, groupe="Zone"):
    d = with_labels(df)
    d["score"] = coords[:, composante]
    coul, ordre = _couleurs(groupe)
    fig = px.box(d, x=groupe, y="score", color=groupe, color_discrete_map=coul, category_orders={groupe: ordre})
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=f"Score sur CP{composante + 1}")
    return finish(fig, f"Comparaison des groupes sur la composante CP{composante + 1}")


def loadings_heatmap(pca_pipeline, n=4):
    comp = pca_pipeline.named_steps["pca"].components_[:n]
    noms = [feature_label(f).replace("Acide ", "") for f in FEATURES]
    fig = go.Figure(go.Heatmap(z=comp.T, x=[f"CP{i}" for i in range(1, n + 1)], y=noms, zmin=-0.7, zmax=0.7,
                               text=[[f"{v:.2f}" for v in ligne] for ligne in comp.T], texttemplate="%{text}",
                               colorscale=[[0, "#5B7F95"], [0.5, "#F7F4EC"], [1, OLIVE]], colorbar=dict(title="poids")))
    return finish(fig, "Contribution des acides gras aux composantes")


# ----------------------------------------------------------------------------- identification
def probability_bars(p, niveau="region"):
    lib = region_label if niveau == "region" else zone_label
    coul = REGION_COLORS if niveau == "region" else ZONE_COLORS
    p = p.sort_values()
    fig = go.Figure(go.Bar(x=p.values, y=[lib(i) for i in p.index], orientation="h",
                           marker=dict(color=[coul.get(i, SAUGE) for i in p.index]),
                           text=[f"{v * 100:.1f} %" for v in p.values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y} : %{x:.1%}<extra></extra>"))
    fig.update_layout(xaxis=dict(range=[0, 1.15], tickformat=".0%"), yaxis_title="", showlegend=False)
    titre = "Probabilités par région" if niveau == "region" else "Probabilités par zone"
    return finish(fig, titre)


def confidence_gauge(valeur, titre="Niveau de confiance"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(valeur * 100, 1), number=dict(suffix=" %", font=dict(size=34, color=OLIVE_DARK)),
        title=dict(text=titre, font=dict(size=14, color=GRIS)),
        gauge=dict(axis=dict(range=[0, 100], tickcolor=GRIS), bar=dict(color=OLIVE_DARK, thickness=0.28),
                   bgcolor=BLANC, borderwidth=0,
                   steps=[dict(range=[0, 60], color="#EBD9D3"), dict(range=[60, 90], color="#F1E6C8"),
                          dict(range=[90, 100], color="#DCE3C8")])))
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=10), height=230)
    return fig


def batch_distribution(res):
    d = res["zone_predite"].map(zone_label).value_counts().reset_index()
    d.columns = ["Zone", "Échantillons"]
    fig = px.bar(d, x="Zone", y="Échantillons", color="Zone", color_discrete_map=COUL_ZONE_FR, text="Échantillons")
    fig.update_layout(showlegend=False, xaxis_title="")
    return finish(fig, "Zones identifiées")


# ----------------------------------------------------------------------------- performances
def confusion_heatmap(matrice, classes, niveau="zone"):
    lib = region_label if niveau == "region" else zone_label
    m = np.array(matrice)
    pct = m / m.sum(axis=1, keepdims=True) * 100
    noms = [lib(c) for c in classes]
    texte = [[f"{m[i, j]}" if m[i, j] else "" for j in range(len(classes))] for i in range(len(classes))]
    fig = go.Figure(go.Heatmap(z=pct, x=noms, y=noms, zmin=0, zmax=100, text=texte, texttemplate="%{text}",
                               colorscale=[[0, "#FBF9F3"], [0.5, SAUGE], [1, OLIVE_DARK]], colorbar=dict(title="%"),
                               hovertemplate="Réel : %{y}<br>Prédit : %{x}<br>%{z:.1f} %<extra></extra>"))
    fig.update_layout(yaxis=dict(autorange="reversed", title="Origine réelle"), xaxis=dict(title="Origine prédite"))
    return finish(fig, "Matrice de confusion (validation croisée)")


def per_class_scores(par_classe, niveau="zone"):
    lib = region_label if niveau == "region" else zone_label
    d = pd.DataFrame(par_classe).T
    d.index = [lib(i) for i in d.index]
    long = d[["precision", "rappel", "f1"]].reset_index().melt(id_vars="index", var_name="Mesure", value_name="Score")
    long["Mesure"] = long["Mesure"].map({"precision": "Précision", "rappel": "Rappel", "f1": "F1"})
    fig = px.bar(long, x="index", y="Score", color="Mesure", barmode="group",
                 color_discrete_map={"Précision": "#5B7F95", "Rappel": OR, "F1": OLIVE})
    fig.update_layout(yaxis=dict(range=[0, 1.05], tickformat=".0%"), xaxis_title="")
    return finish(fig, "Performance par classe", legende_bas=True)


def models_comparison(comparaison, cible="zone"):
    d = pd.DataFrame(comparaison)
    d = d[d.cible == cible].sort_values("f1_macro")
    couleurs = [OLIVE if v == d["f1_macro"].max() else SAUGE for v in d["f1_macro"]]
    fig = go.Figure(go.Bar(x=d["f1_macro"], y=d["modele"], orientation="h", marker_color=couleurs,
                           error_x=dict(type="data", array=d["f1_ecart_type"], color=GRIS),
                           text=[f"{v:.3f}" for v in d["f1_macro"]], textposition="inside",
                           hovertemplate="%{y} : F1 = %{x:.3f}<extra></extra>"))
    fig.update_layout(xaxis=dict(range=[max(0, d["f1_macro"].min() - 0.08), 1.0], title="F1 macro"), yaxis_title="")
    return finish(fig, "Modèles évalués (validation croisée)")


def history_timeline(log):
    d = log.copy()
    d["jour"] = pd.to_datetime(d["date"], errors="coerce").dt.date
    d = d.groupby("jour").size().reset_index(name="Analyses")
    fig = px.bar(d, x="jour", y="Analyses", color_discrete_sequence=[OLIVE])
    fig.update_layout(xaxis_title="", yaxis_title="Échantillons analysés")
    return finish(fig, "Activité d'identification")


# ----------------------------------------------------------------------------- analyses avancées
def typicity_histogram(reference, echantillons=None, noms=None, seuils=(95, 99)):
    ref = np.asarray(reference)
    lim = max(np.percentile(ref, 99.5) * 1.6, (max(echantillons) * 1.1) if echantillons is not None and len(echantillons) else 0)
    fig = go.Figure(go.Histogram(x=np.clip(ref, 0, lim), nbinsx=45, marker=dict(color=SAUGE, line=dict(color=BLANC, width=0.5)),
                                 name="Huiles de référence", hovertemplate="distance %{x:.1f} : %{y} huiles<extra></extra>"))
    for s, coul, nom in [(seuils[0], OR, "vigilance"), (seuils[1], ROUGE, "alerte")]:
        v = float(np.percentile(ref, s))
        fig.add_vline(x=v, line_dash="dash", line_color=coul, annotation_text=f"{nom} ({s}e centile)",
                      annotation_position="top right", annotation_font=dict(size=11, color=coul))
    if echantillons is not None:
        for i, d in enumerate(echantillons):
            nom = noms[i] if noms else "Échantillon"
            fig.add_vline(x=min(float(d), lim), line_color=OLIVE_DARK, line_width=3,
                          annotation_text=nom if len(echantillons) <= 3 else None, annotation_position="top left")
    fig.update_layout(xaxis_title="Distance à la zone connue la plus proche", yaxis_title="Huiles de référence",
                      showlegend=False, xaxis_range=[0, lim])
    return finish(fig, "Typicité : l'échantillon ressemble-t-il aux huiles connues ?")


def explanation_bars(expl, zone_predite, zone_rivale):
    d = expl.sort_values("score")
    couleurs = [OLIVE if v > 0.5 else (OR if v < -0.5 else "#CFC8B4") for v in d["score"]]
    fig = go.Figure(go.Bar(x=d["score"], y=d["Acide gras"].str.replace("Acide ", ""), orientation="h",
                           marker_color=couleurs,
                           customdata=np.stack([d["Échantillon (%)"], d.iloc[:, 3], d.iloc[:, 4]], axis=1),
                           hovertemplate="%{y}<br>Échantillon : %{customdata[0]:.2f} %<br>"
                                         f"{zone_label(zone_predite)} : " + "%{customdata[1]:.2f} %<br>"
                                         f"{zone_label(zone_rivale)} : " + "%{customdata[2]:.2f} %<extra></extra>"))
    fig.add_vline(x=0, line_color="#BDB6A0")
    m = max(3, float(np.abs(d["score"]).max()) * 1.15)
    fig.update_layout(xaxis=dict(range=[-m, m], title=f"← plutôt {zone_label(zone_rivale)}        "
                                                       f"plutôt {zone_label(zone_predite)} →"),
                      yaxis_title="", showlegend=False)
    return finish(fig, f"Pourquoi {zone_label(zone_predite)} plutôt que {zone_label(zone_rivale)} ?")


def sensitivity_lines(sens, acide, valeur_actuelle):
    zones = [c for c in sens.columns[1:] if sens[c].max() >= 0.05]
    fig = go.Figure()
    for z in zones:
        fig.add_scatter(x=sens["valeur"], y=sens[z], mode="lines", name=zone_label(z),
                        line=dict(color=ZONE_COLORS.get(z, SAUGE), width=3),
                        hovertemplate=f"{zone_label(z)} : " + "%{y:.1%}<extra></extra>")
    fig.add_vline(x=valeur_actuelle, line_dash="dash", line_color=OLIVE_DARK, annotation_text="valeur saisie")
    fig.update_layout(xaxis_title=f"{feature_label(acide)} (%)", yaxis=dict(title="Probabilité", tickformat=".0%",
                                                                           range=[0, 1.05]), hovermode="x unified")
    return finish(fig, f"Effet de l'{feature_label(acide).lower()} sur la zone prédite", legende_bas=True)


def range_position(pos, zone):
    d = pos.copy()
    largeur = (d["95e centile"] - d["5e centile"]).replace(0, np.nan)
    d["x"] = ((d["Échantillon"] - d["5e centile"]) / largeur).fillna(0.5).clip(-1.5, 2.5)
    noms = d["Acide gras"].str.replace("Acide ", "")
    fig = go.Figure()
    fig.add_bar(x=[1] * len(d), base=[0] * len(d), y=noms, orientation="h", marker_color="rgba(138,154,91,0.25)",
                hoverinfo="skip", showlegend=False, width=0.55)
    couleurs = [OLIVE if s == "Dans la plage" else ROUGE for s in d["Situation"]]
    fig.add_scatter(x=d["x"], y=noms, mode="markers", marker=dict(size=14, color=couleurs, line=dict(width=1.5, color=BLANC)),
                    customdata=np.stack([d["Échantillon"], d["5e centile"], d["95e centile"]], axis=1), showlegend=False,
                    hovertemplate="%{y} : %{customdata[0]:.2f} %<br>plage typique %{customdata[1]:.2f} – %{customdata[2]:.2f} %<extra></extra>")
    fig.update_layout(xaxis=dict(range=[-1.6, 2.6], tickvals=[0, 1], ticktext=["5e centile", "95e centile"], zeroline=False),
                      yaxis=dict(autorange="reversed"))
    return finish(fig, f"Position par rapport aux huiles de {zone_label(zone)} (bande = 90 % des huiles)")


def zone_map_highlight(df, zone):
    fig = zones_map(df)
    lat, lon = ZONE_COORDS[zone]
    fig.add_scattergeo(lat=[lat], lon=[lon], mode="markers", marker=dict(size=46, color="rgba(0,0,0,0)",
                       line=dict(width=3, color=ROUGE)), hoverinfo="skip", showlegend=False)
    return finish(fig, f"Localisation indicative : {zone_label(zone)}")


def zone_vs_global(df, zone):
    m = (df.loc[df.area == zone, FEATURES].mean() - df[FEATURES].mean()) / df[FEATURES].std()
    d = pd.DataFrame({"Acide": [feature_label(f).replace("Acide ", "") for f in FEATURES], "Écart": m.values})
    d = d.sort_values("Écart")
    fig = go.Figure(go.Bar(x=d["Écart"], y=d["Acide"], orientation="h",
                           marker_color=[OLIVE if v > 0 else "#5B7F95" for v in d["Écart"]],
                           text=[f"{v:+.1f}" for v in d["Écart"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y} : %{x:+.2f} écart-type<extra></extra>"))
    fig.add_vline(x=0, line_color="#BDB6A0")
    fig.update_layout(xaxis_title="Écart à la moyenne de toutes les huiles (en écarts-types)", yaxis_title="")
    return finish(fig, f"Signature chimique de {zone_label(zone)}")


def nearest_zones(distances, zone):
    d = distances.drop(zone).sort_values()
    fig = go.Figure(go.Bar(x=d.values, y=[zone_label(z) for z in d.index], orientation="h",
                           marker_color=[ZONE_COLORS.get(z, SAUGE) for z in d.index],
                           hovertemplate="%{y} : distance %{x:.2f}<extra></extra>"))
    fig.update_layout(xaxis_title="Distance chimique entre profils moyens", yaxis=dict(autorange="reversed", title=""))
    return finish(fig, "Zones chimiquement les plus proches")


VERDICT_COLORS = {"Conforme": OLIVE, "À vérifier": OR, "Non conforme": ROUGE, "Hors référentiel": "#7A6A8C"}


def verdict_donut(verdicts):
    c = pd.Series(verdicts).value_counts()
    ordre = [v for v in ["Conforme", "À vérifier", "Non conforme", "Hors référentiel"] if v in c.index]
    fig = go.Figure(go.Pie(labels=ordre, values=[c[v] for v in ordre], hole=0.62, sort=False,
                           marker=dict(colors=[VERDICT_COLORS[v] for v in ordre], line=dict(color=BLANC, width=2)),
                           textinfo="value+percent", hovertemplate="%{label} : %{value}<extra></extra>"))
    fig.update_layout(annotations=[dict(text=f"{int(c.sum())}<br>contrôles", showarrow=False, font=dict(size=14, color=GRIS))])
    return finish(fig, "Résultat des contrôles", legende_bas=True)


# ----------------------------------------------------------------------------- profils naturels (regroupement)
def clustering_scan(scan, methode):
    s = scan[scan["methode"] == methode]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s["k"], y=s["silhouette"], mode="lines+markers", name="Netteté des groupes",
                             line=dict(color=OLIVE, width=3)))
    fig.add_trace(go.Scatter(x=s["k"], y=s["accord_zone"], mode="lines+markers", name="Accord avec les zones",
                             line=dict(color=OR, width=3, dash="dash")))
    fig.add_trace(go.Scatter(x=s["k"], y=s["accord_region"], mode="lines+markers", name="Accord avec les régions",
                             line=dict(color="#5B7F95", width=3, dash="dot")))
    fig.update_xaxes(title="Nombre de groupes", dtick=1)
    fig.update_yaxes(title="Score (0 à 1)", range=[0, 1])
    return finish(fig, "Qualité du regroupement selon le nombre de groupes", legende_bas=True)


def clusters_pca(coords, groupes, variance=None):
    lab = pd.Series([f"Groupe {g}" for g in groupes])
    ordre = [f"Groupe {g}" for g in sorted(set(groupes))]
    fig = px.scatter(x=coords[:, 0], y=coords[:, 1], color=lab, category_orders={"color": ordre},
                     color_discrete_sequence=SEQUENCE, opacity=0.8,
                     labels={"color": "Groupe", "x": "CP1", "y": "CP2"})
    fig.update_traces(marker=dict(size=7, line=dict(width=0.4, color=BLANC)))
    t = lambda i: f"CP{i + 1}" + (f" ({variance[i] * 100:.1f} %)".replace(".", ",") if variance is not None else "")
    fig.update_xaxes(title=t(0))
    fig.update_yaxes(title=t(1))
    return finish(fig, "Groupes formés automatiquement", legende_bas=True)


def clusters_composition(table):
    fig = px.imshow(table.values, x=list(table.columns), y=list(table.index), text_auto=True,
                    color_continuous_scale=[[0, BLANC], [0.5, SAUGE], [1, OLIVE_DARK]], aspect="auto")
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(side="top", title="")
    return finish(fig, "Répartition des zones de production dans chaque groupe")


def clusters_profiles(prof):
    fig = px.imshow(prof.values.round(2), x=[feature_label(f) for f in prof.columns], y=list(prof.index),
                    text_auto=True, color_continuous_scale=[[0, "#5B7F95"], [0.5, BLANC], [1, ROUGE]],
                    zmin=-2.5, zmax=2.5, aspect="auto")
    fig.update_layout(coloraxis_colorbar=dict(title="écart"))
    return finish(fig, "Signature chimique de chaque groupe (écart à la moyenne, en écarts-types)")
