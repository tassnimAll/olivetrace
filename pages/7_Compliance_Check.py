"""Contrôle de conformité : vérifier qu'une huile correspond à l'origine déclarée sur son étiquette."""
import unicodedata

import pandas as pd
import streamlit as st

from utils import visualization as viz
from utils.config import FEATURES, ZONE_LABELS, ZONE_TO_REGION, ZONES, fr, region_label, zone_label
from utils.data_loader import append_log
from utils.data_validation import read_uploaded_csv, validate_batch, validate_sample
from utils.export import batch_report_pdf, sample_report_pdf, to_csv_bytes
from utils.insights import (CONFORMITY_REGION, CONFORMITY_ZONE, conformity, enrich, explain, explanation_sentence,
                            typicity, typicity_sentence)
from utils.prediction import predict, probabilities, results_for_display
from utils.ui import (chart, get_artifacts, get_data, get_profiles, page_header, sample_form, show_messages, table,
                      zone_option_label)

df = get_data()
artefacts = get_artifacts()
carte = artefacts["carte"]
profils = get_profiles()

page_header("Contrôle de conformité",
            "Vérifiez qu'un échantillon correspond à l'origine déclarée sur son étiquette ou dans sa documentation")

ICONES = {"Conforme": ":material/verified:", "À vérifier": ":material/help:", "Non conforme": ":material/gpp_bad:",
          "Hors référentiel": ":material/explore_off:"}


def afficher_verdict(verdict, motif):
    if verdict == "Conforme":
        st.success(f"**{verdict}** — {motif}", icon=ICONES[verdict])
    elif verdict == "À vérifier":
        st.warning(f"**{verdict}** — {motif}", icon=ICONES[verdict])
    else:
        st.error(f"**{verdict}** — {motif}", icon=ICONES[verdict])


with st.expander("Règles de décision"):
    st.markdown(
        f"- **Conforme** : la zone déclarée a une probabilité d'au moins {fr(CONFORMITY_ZONE * 100, 0)} % et le profil est typique.\n"
        f"- **À vérifier** : la zone déclarée est probable mais le profil est inhabituel, ou seule la région déclarée "
        f"est confirmée (probabilité d'au moins {fr(CONFORMITY_REGION * 100, 0)} %) : confusion possible entre zones voisines.\n"
        "- **Non conforme** : le profil correspond à une autre région que celle déclarée.\n"
        "- **Hors référentiel** : le profil ne ressemble à aucune zone connue (au-delà du 99e centile de typicité) ; "
        "aucune conclusion n'est possible.\n\n"
        "Le verdict est une aide à la décision : un résultat « Non conforme » justifie une analyse officielle, "
        "il ne constitue pas une preuve de fraude.")

onglet_un, onglet_lot = st.tabs(["Contrôler un échantillon", "Contrôler un lot (fichier)"])

# ============================================================================= UN ÉCHANTILLON
with onglet_un:
    def choix_origine():
        return st.selectbox("Origine déclarée (zone de production)", ZONES, format_func=zone_option_label,
                            key="conf_zone")

    reference, valeurs, envoye, zone_declaree = sample_form("conf", carte, "Contrôler l'origine déclarée",
                                                            ":material/fact_check:", choix_origine)
    if envoye:
        controle = validate_sample(valeurs)
        if controle["erreurs"]:
            show_messages(controle)
        else:
            for m in controle["avertissements"]:
                st.warning(m, icon=":material/warning:")
            with st.spinner("Contrôle en cours…"):
                res = enrich(predict(pd.DataFrame([{**valeurs, "reference": reference}]), artefacts), profils)
                typ = typicity(res[FEATURES], profils).iloc[0]
                verdict = conformity(res.iloc[0], typ, zone_declaree)
                res["zone_declaree"] = zone_declaree
                res["verdict"] = verdict["verdict"]
                append_log(res, "Contrôle de conformité")
            st.session_state["controle"] = {"res": res, "verdict": verdict}

    if "controle" in st.session_state:
        res = st.session_state["controle"]["res"]
        verdict = st.session_state["controle"]["verdict"]
        ligne = res.iloc[0]
        p_zone = probabilities(ligne, "zone")
        zd = verdict["zone_declaree"]

        st.subheader(f"Verdict — {ligne['reference']}")
        afficher_verdict(verdict["verdict"], verdict["motif"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Origine déclarée", zone_label(zd), region_label(verdict["region_declaree"]), delta_color="off")
        c2.metric("Probabilité de la zone déclarée", f"{fr(verdict['p_zone_declaree'] * 100, 1)} %")
        c3.metric("Zone la plus probable", zone_label(ligne["zone_predite"]), f"{fr(ligne['confiance_zone'] * 100, 1)} %",
                  delta_color="off")
        c4.metric("Typicité", ligne["typicite"], f"indice {fr(ligne['indice_typicite'], 0)} / 100", delta_color="off")

        rivale = zd if zd != ligne["zone_predite"] else p_zone.index[1]
        expl = explain(ligne, ligne["zone_predite"], rivale, profils)
        phrase_expl = explanation_sentence(expl, ligne["zone_predite"], rivale)
        phrase_typ = typicity_sentence({"centile": ligne["indice_typicite"], "typicite": ligne["typicite"]})

        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                fig = viz.probability_bars(p_zone, "zone")
                fig.update_traces(marker_line_width=[3 if z == zd else 0 for z in p_zone.sort_values().index],
                                  marker_line_color=viz.ROUGE)
                chart(fig.update_layout(title=dict(text="Probabilités par zone (zone déclarée encadrée)")), 400)
        with g2:
            with st.container(border=True):
                chart(viz.typicity_histogram(profils["reference"], [ligne["distance_typicite"]], ["Échantillon"]), 400)
        st.caption(phrase_typ)
        if zd != ligne["zone_predite"]:
            st.markdown(f"**Pourquoi {zone_label(ligne['zone_predite'])} plutôt que la zone déclarée ?**")
        else:
            st.markdown(f"**Ce qui confirme {zone_label(zd)} face à la zone suivante ({zone_label(rivale)})**")
        st.info(phrase_expl, icon=":material/lightbulb:")
        with st.container(border=True):
            chart(viz.explanation_bars(expl, ligne["zone_predite"], rivale), 400)

        b1, b2, _ = st.columns([1, 1, 2])
        b1.download_button("Rapport de contrôle (PDF)",
                           sample_report_pdf(ligne, carte, {"conformite": verdict, "typicite": phrase_typ,
                                                            "explication": phrase_expl}),
                           f"OliveTrace_controle_{str(ligne['reference']).replace(' ', '_')}.pdf", "application/pdf",
                           icon=":material/picture_as_pdf:", type="primary", use_container_width=True)
        if b2.button("Nouveau contrôle", icon=":material/restart_alt:", use_container_width=True):
            del st.session_state["controle"]
            st.rerun()

# ============================================================================= UN LOT
COLONNES_DECLAREES = ["zone_declaree", "zone declaree", "origine_declaree", "origine declaree", "zone", "area",
                      "declared_area", "origine", "provenance"]


def _norm(x):
    return unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().strip().lower().replace("_", " ")


CORRESPONDANCE = {**{_norm(z): z for z in ZONES}, **{_norm(l): z for z, l in ZONE_LABELS.items()},
                  **{_norm(z).replace("-", " "): z for z in ZONES}}

with onglet_lot:
    st.markdown("Importez un CSV avec les **8 colonnes d'acides gras** et, si possible, une colonne "
                "**`zone_declaree`** (nom de zone en anglais ou en français, par exemple `Sicily` ou `Sicile`). "
                "Sans cette colonne, choisissez une origine déclarée commune à tout le lot.")
    modele = df.sample(12, random_state=11)[["echantillon", "area"] + FEATURES]
    modele = modele.rename(columns={"echantillon": "reference", "area": "zone_declaree"})
    modele.loc[modele.index[:3], "zone_declaree"] = ["Umbria", "Sicily", "West-Liguria"]
    st.download_button("Télécharger un fichier exemple (dont 3 déclarations erronées)", to_csv_bytes(modele),
                       "OliveTrace_exemple_controle.csv", "text/csv", icon=":material/description:")

    fichier = st.file_uploader("Fichier à contrôler (CSV)", type=["csv"], key="conf_file")
    if fichier is None:
        st.session_state.pop("controle_lot", None)
        st.info("Aucun fichier importé.", icon=":material/upload_file:")
    else:
        identifiant = f"{fichier.name}-{fichier.size}"
        if st.session_state.get("controle_lot", {}).get("id") != identifiant:
            st.session_state.pop("controle_lot", None)
        try:
            brut = read_uploaded_csv(fichier)
        except Exception as e:
            st.error(f"Le fichier n'a pas pu être lu : {e}", icon=":material/error:")
            st.stop()
        validation = validate_batch(brut)
        show_messages(validation["rapport"])

        col_decl = next((c for c in brut.columns if _norm(c) in [_norm(x) for x in COLONNES_DECLAREES]), None)
        if validation["valide"]:
            if col_decl:
                declarees = brut[col_decl].map(lambda v: CORRESPONDANCE.get(_norm(v)) if pd.notna(v) else None)
                inconnues = brut.loc[declarees.isna(), col_decl].dropna().unique()
                st.info(f"Origine déclarée lue dans la colonne « {col_decl} ».", icon=":material/info:")
                if len(inconnues):
                    st.warning("Origines non reconnues (lignes ignorées) : " + ", ".join(map(str, inconnues[:8])),
                               icon=":material/warning:")
            else:
                commune = st.selectbox("Origine déclarée pour tout le lot", ZONES, format_func=zone_option_label,
                                       key="conf_lot_zone")
                declarees = pd.Series([commune] * len(brut))
            lignes_ok = validation["lignes_valides"] & declarees.notna().values
            lancer = st.button(f"Contrôler {int(lignes_ok.sum())} échantillon(s)", type="primary",
                               icon=":material/fact_check:", disabled=not lignes_ok.any())
            if lancer and lignes_ok.any():
                donnees = validation["donnees"][lignes_ok]
                with st.spinner("Contrôle en cours…"):
                    res = enrich(predict(donnees, artefacts), profils)
                    typ = typicity(res[FEATURES], profils)
                    verdicts = [conformity(res.iloc[i], typ.iloc[i], z)
                                for i, z in enumerate(declarees[lignes_ok].values)]
                    res["zone_declaree"] = [v["zone_declaree"] for v in verdicts]
                    res["verdict"] = [v["verdict"] for v in verdicts]
                    res["motif"] = [v["motif"] for v in verdicts]
                    res["p_zone_declaree"] = [v["p_zone_declaree"] for v in verdicts]
                    append_log(res, f"Contrôle {fichier.name}")
                st.session_state["controle_lot"] = {"id": identifiant, "nom": fichier.name, "res": res}

        if "controle_lot" in st.session_state:
            res = st.session_state["controle_lot"]["res"]
            nom = st.session_state["controle_lot"]["nom"]
            st.subheader("Résultats du contrôle")
            v = res["verdict"].value_counts()
            k = st.columns(4)
            for col, nom_v in zip(k, ["Conforme", "À vérifier", "Non conforme", "Hors référentiel"]):
                col.metric(nom_v, int(v.get(nom_v, 0)), f"{fr(v.get(nom_v, 0) / len(res) * 100, 0)} %", delta_color="off")
            g1, g2 = st.columns([1, 1.6])
            with g1:
                with st.container(border=True):
                    chart(viz.verdict_donut(res["verdict"]), 380)
            with g2:
                choix = st.multiselect("Afficher", ["Conforme", "À vérifier", "Non conforme", "Hors référentiel"],
                                       default=["À vérifier", "Non conforme", "Hors référentiel"])
                vue = pd.DataFrame({
                    "Référence": res["reference"], "Verdict": res["verdict"],
                    "Origine déclarée": res["zone_declaree"].map(zone_label),
                    "Proba. zone déclarée": res["p_zone_declaree"],
                    "Zone la plus probable": res["zone_predite"].map(zone_label),
                    "Typicité": res["typicite"], "Motif": res["motif"],
                })
                table(vue[vue["Verdict"].isin(choix)], 330, hide_index=True, column_config={
                    "Proba. zone déclarée": st.column_config.ProgressColumn("Proba. zone déclarée", min_value=0.0,
                                                                           max_value=1.0, format="%.2f")})
            export = pd.concat([vue, results_for_display(res).drop(columns=["Référence"])], axis=1)
            e1, e2, _ = st.columns([1, 1, 2])
            e1.download_button("Exporter le contrôle (CSV)", to_csv_bytes(export),
                               f"OliveTrace_controle_{nom.rsplit('.', 1)[0]}.csv", "text/csv",
                               icon=":material/download:", type="primary", use_container_width=True)
            e2.download_button("Rapport PDF du contrôle", batch_report_pdf(res, nom, carte),
                               f"OliveTrace_controle_{nom.rsplit('.', 1)[0]}.pdf", "application/pdf",
                               icon=":material/picture_as_pdf:", use_container_width=True)
