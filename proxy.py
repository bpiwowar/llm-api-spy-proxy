#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["nicegui>=3", "aiohttp", "zstandard"]
# ///
"""Proxy espion : montre ce qu'un agent (opencode…) envoie vraiment au modèle.

Un seul serveur, sur http://localhost:8765 :
- /v1/… : le proxy, vers n'importe quelle API compatible OpenAI. Les API en amont sont
  nommées (./proxy.py add NOM URL) et choisies par le préfixe du nom du modèle :
  « albert:gpt-oss-120b » va à l'API « albert », « ollama:gemma4:26b » à « ollama »
  (le préfixe est retiré avant l'envoi) ;
- / : l'interface, dans le navigateur. À gauche la liste des requêtes ; à droite, pour
  la requête choisie, ce qui est envoyé au modèle (model, messages, tools…) et ce qu'il
  renvoie, au fil de l'eau.

Journal : journal/NNN-requete.json et .md (requête), NNN-reponse.txt (réponse brute).

Les amonts sont enregistrés dans ~/.config/llm-api-spy-proxy/config.json (ou --config).
La clé d'API de l'amont NOM est prise dans la variable donnée par « add --key-env »,
sinon NOM_API_KEY (ex. OPENAI_API_KEY), sinon dans la configuration globale d'opencode
(provider.NOM.options.apiKey), et ajoutée aux requêtes : le client n'a pas besoin de la
connaître. Elle n'est jamais affichée ni enregistrée.

Usage :
    ./proxy.py add ollama http://localhost:11434/v1
    ./proxy.py add openai https://api.openai.com/v1
    ./proxy.py list
    ./proxy.py                            # lance le proxy (= ./proxy.py serve)
    ./proxy.py opencode --global          # montre la config opencode à ajouter
    ./proxy.py opencode --global --apply  # et l'écrit
"""

import argparse
import difflib
import gzip
import json
import os
import re
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import zstandard
from aiohttp import ClientSession, ClientTimeout
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse
from nicegui import app, ui

JOURNAL = Path(__file__).resolve().parent / "journal"

# En-têtes à ne pas recopier tels quels vers l'amont ou vers le client
SAUTE = {
    "host",
    "content-length",
    "content-encoding",
    "accept-encoding",
    "transfer-encoding",
    "connection",
}


# ---------------------------------------------------------------- mise en forme


def decompresse(corps: bytes, encodage: str) -> bytes:
    if encodage == "gzip":
        return gzip.decompress(corps)
    if encodage == "zstd":
        return zstandard.ZstdDecompressor().decompressobj().decompress(corps)
    return corps


def texte_message(m: dict) -> str:
    """Contenu d'un message (chaîne, ou liste de parties)."""
    c = m.get("content")
    if isinstance(c, list):
        c = " ".join(p.get("text", f"[{p.get('type')}]") for p in c)
    return c or ""


def visible(texte: str) -> str:
    """Texte tel qu'envoyé : balises (<message>…) visibles, retours à la ligne gardés."""
    return texte.replace("<", "\\<").replace("\n", "  \n")


def nb(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def corps_message(m: dict) -> str:
    """Raisonnement renvoyé, texte et appels d'outil d'un message, en markdown."""
    res = []
    raisonnement = m.get("reasoning_content") or m.get("reasoning")
    if raisonnement:
        res.append(f"*Raisonnement (renvoyé au modèle) :*\n\n{visible(raisonnement)}\n")
    if m.get("content"):
        res.append(visible(texte_message(m)) + "\n")
    for t in m.get("tool_calls") or []:
        res.append(
            f"**Appel d'outil** : `{t['function']['name']}` "
            f"`{t['function']['arguments']}`\n"
        )
    return "\n".join(res)


def bloc_message(i: int, m: dict) -> str:
    return f"## Message {i} : {m['role']}\n\n" + corps_message(m)


def signature(f: dict) -> str:
    """nom(a: integer, b?: string) d'après le schéma JSON des paramètres."""
    params = f.get("parameters", {})
    requis = set(params.get("required", []))
    args = [
        f"{nom}{'' if nom in requis else '?'}: "
        + (p.get("type") or "|".join(x.get("type", "…") for x in p.get("anyOf", [])))
        for nom, p in params.get("properties", {}).items()
    ]
    return f"{f.get('name')}({', '.join(args)})"


def bloc_outils(outils: list) -> str:
    res = [f"## Outils ({len(outils)})\n"]
    for t in outils:
        f = t.get("function", {})
        params = json.dumps(f.get("parameters", {}), indent=2, ensure_ascii=False)
        res.append(
            f"### {f.get('name')}\n\n```json\n{params}\n```\n\n"
            f"{visible(f.get('description', ''))}\n"
        )
    return "\n".join(res)


def en_clair(num: int, req: dict) -> str:
    """La requête complète, lisible : messages dans l'ordre, puis les outils."""
    res = [f"# Requête {num} (modèle {req.get('model')})\n"]
    res += [bloc_message(i, m) for i, m in enumerate(req.get("messages", []), 1)]
    res.append(bloc_outils(req.get("tools", [])))
    return "\n".join(res)


def empreinte(x) -> int:
    return hash(json.dumps(x, sort_keys=True, ensure_ascii=False))


def apercu(texte: str, n: int = 90) -> str:
    t = " ".join(texte.split())
    return t[:n] + (" …" if len(t) > n else "")


# ---------------------------------------------------------------- un échange


@dataclass
class Echange:
    num: int
    req: dict
    service: str
    url: str = ""
    deja: int = 0  # messages déjà envoyés dans la requête précédente
    outils_identiques: bool = False
    statut: int | None = None  # None : pas encore de réponse
    fini: bool = False
    texte: str = ""
    raisonnement: str = ""
    appels: dict = field(default_factory=dict)
    usage: dict | None = None
    morceaux: int = 0
    brut: bytearray = field(default_factory=bytearray)
    tampon: bytes = b""
    version: int = 0  # change à chaque morceau reçu

    def __post_init__(self) -> None:
        self.cherche = json.dumps(self.req, ensure_ascii=False).lower()

    def compare(self, vues: dict) -> None:
        """Repère ce qui a déjà été envoyé dans la requête précédente de la conversation.

        vues : pour chaque conversation (repérée par son prompt système), le nombre
        de messages déjà vus et l'empreinte des outils.
        """
        messages = self.req.get("messages", [])
        outils = self.req.get("tools", [])
        conv = empreinte([m for m in messages if m["role"] == "system"])
        self.deja, outils_vus = vues.get(conv, (0, None))
        self.outils_identiques = outils_vus == empreinte(outils)
        vues[conv] = (len(messages), empreinte(outils))

    def contient(self, terme: str) -> bool:
        terme = terme.lower()
        return (
            terme in self.cherche or terme in self.brut.decode(errors="replace").lower()
        )

    # -- réception

    def lit(self, d: dict) -> None:
        self.usage = d.get("usage") or self.usage
        for choix in d.get("choices", []):
            delta = choix.get("delta") or choix.get("message") or {}
            self.texte += delta.get("content") or ""
            self.raisonnement += (
                delta.get("reasoning_content") or delta.get("reasoning") or ""
            )
            for t in delta.get("tool_calls") or []:
                a = self.appels.setdefault(
                    t.get("index", 0), {"name": "", "arguments": ""}
                )
                f = t.get("function", {})
                a["name"] += f.get("name") or ""
                a["arguments"] += f.get("arguments") or ""

    def recoit(self, morceau: bytes) -> None:
        self.brut += morceau
        self.version += 1
        if not self.req.get("stream"):
            return  # un seul JSON, lu à la fin
        self.tampon += morceau
        *lignes, self.tampon = self.tampon.split(b"\n")
        for ligne in lignes:
            ligne = ligne.strip()
            if not ligne.startswith(b"data:"):
                continue
            self.morceaux += 1
            ligne = ligne[5:].strip()
            if ligne and ligne != b"[DONE]":
                try:
                    self.lit(json.loads(ligne))
                except json.JSONDecodeError:
                    pass

    def termine(self) -> None:
        recu = self.brut.decode(errors="replace")
        if self.statut is not None and self.statut >= 400:
            self.texte = recu
        elif not self.req.get("stream"):
            try:
                self.lit(json.loads(recu))
            except json.JSONDecodeError:
                pass
        (JOURNAL / f"{self.num:03d}-reponse.txt").write_text(recu)
        self.fini = True
        self.version += 1

    # -- affichage

    @property
    def etat(self) -> tuple[str, str]:
        """Ce qu'a fait le modèle, et une couleur."""
        if self.statut is not None and self.statut >= 400:
            return f"erreur {self.statut}", "negative"
        noms = [a["name"] for a in self.appels.values() if a["name"]]
        if noms:
            texte, couleur = "→ " + ", ".join(noms), "orange-9"
        elif self.texte:
            texte, couleur = "→ texte", "positive"
        else:
            texte, couleur = "", "grey"
        if not self.fini:
            texte = (texte + " …").strip()
        if self.usage:
            texte += f" · {nb(self.usage.get('prompt_tokens') or 0)} tk"
        return texte, couleur

    def recu(self) -> str:
        res = [f"# ⬅ Reçu de {self.service}\n"]
        if self.statut is None:
            return res[0] + "\n*En attente de la réponse…*"
        info = f"HTTP {self.statut}"
        if self.morceaux:
            info += f", envoyé au fil de l'eau en {self.morceaux} morceaux"
        if not self.fini:
            info += " (en cours…)"
        res.append(f"`{info}` (réponse brute : `journal/{self.num:03d}-reponse.txt`)\n")
        if self.statut >= 400:
            res.append(f"## Erreur {self.statut}\n\n```\n{self.texte}\n```\n")
        if self.raisonnement.strip():
            res.append(f"## Raisonnement\n\n{visible(self.raisonnement.strip())}\n")
        if self.texte.strip() and self.statut < 400:
            res.append(f"## Texte\n\n{visible(self.texte.strip())}\n")
        for a in self.appels.values():
            res.append(
                f"## Demande d'appel d'outil : `{a['name']}`\n\n"
                f"```json\n{a['arguments']}\n```\n"
            )
        if self.usage:
            res.append(
                f"## Tokens\n\n{nb(self.usage.get('prompt_tokens') or 0)} en entrée, "
                f"{nb(self.usage.get('completion_tokens') or 0)} en sortie."
            )
            details = self.usage.get("prompt_tokens_details") or {}
            if details.get("cached_tokens"):
                res.append(
                    f"dont {nb(details['cached_tokens'])} tokens d'entrée déjà en cache."
                )
        return "\n".join(res)


class Espion:
    """L'état partagé entre le proxy et toutes les pages ouvertes."""

    def __init__(self, amonts: dict[str, str], port: int, cles: dict[str, str]) -> None:
        self.amonts, self.port, self.cles = amonts, port, cles
        self.prochain = 1  # numéro de la prochaine requête
        self.vues: dict = {}
        self.echanges: dict[int, Echange] = {}
        # sessions : (numéro de la première requête, nom)
        self.sessions: list[tuple[int, str]] = []
        self.client: ClientSession | None = None

    @property
    def version(self) -> tuple:
        """Change dès qu'un échange arrive, avance, qu'une session commence…"""
        return len(self.sessions), tuple(
            (e.num, e.version) for e in self.echanges.values()
        )

    def nouvel_echange(self, req: dict, service: str) -> "Echange":
        e = Echange(self.prochain, req, service)
        self.prochain += 1
        e.compare(self.vues)
        self.echanges[e.num] = e
        return e

    def nouvelle_session(self, nom: str) -> None:
        """Une limite dans la liste : les requêtes suivantes sont de cette session.

        Le repérage de ce qui a « déjà été envoyé » repart de zéro, et la limite est
        notée dans journal/sessions.tsv.
        """
        self.sessions.append((self.prochain, nom))
        self.vues.clear()
        JOURNAL.mkdir(exist_ok=True)
        with (JOURNAL / "sessions.tsv").open("a") as f:
            f.write(f"{self.prochain:03d}\t{time.strftime('%Y-%m-%d %H:%M')}\t{nom}\n")

    def vider(self) -> None:
        """Vide la liste (le journal est conservé, la numérotation continue)."""
        self.echanges.clear()
        self.sessions.clear()
        self.vues.clear()


espion: Espion  # créé dans main()


# ---------------------------------------------------------------- proxy


@app.api_route(
    "/v1/{chemin:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"]
)
async def relais(requete: Request, chemin: str):
    corps = decompresse(
        await requete.body(), requete.headers.get("content-encoding", "")
    )
    entetes = {k: v for k, v in requete.headers.items() if k.lower() not in SAUTE}

    # hors chat/completions (ex. GET /v1/models) : le premier amont
    echange, service = None, next(iter(espion.amonts))
    if requete.method == "POST" and chemin.endswith("chat/completions"):
        req = json.loads(corps)
        # « ollama:gemma4:26b » -> service ollama, modèle gemma4:26b
        service, _, modele = req.get("model", "").partition(":")
        if service not in espion.amonts:
            return JSONResponse(
                {
                    "error": f"modèle « {req.get('model')} » : préfixez-le par "
                    + " ou ".join(f"« {s}: »" for s in espion.amonts)
                },
                status_code=400,
            )
        corps = json.dumps({**req, "model": modele}).encode()
        echange = espion.nouvel_echange(req, service)
        JOURNAL.mkdir(exist_ok=True)
        base = JOURNAL / f"{echange.num:03d}-requete"
        base.with_suffix(".json").write_text(
            json.dumps(req, indent=2, ensure_ascii=False)
        )
        base.with_suffix(".md").write_text(en_clair(echange.num, req))

    if espion.cles.get(service):
        # la clé est ajoutée ici : le client n'a pas besoin de la connaître
        entetes = {k: v for k, v in entetes.items() if k.lower() != "authorization"}
        entetes["Authorization"] = f"Bearer {espion.cles[service]}"
    url = f"{espion.amonts[service]}/{chemin}"
    if requete.url.query:
        url += "?" + requete.url.query
    if echange is not None:
        echange.url = url

    try:
        amont = await espion.client.request(
            requete.method, url, data=corps, headers=entetes
        )
    except OSError as err:
        if echange is not None:
            echange.statut = 502
            echange.recoit(f"{service} injoignable ({url}) : {err}".encode())
            echange.termine()
        return JSONResponse({"error": f"{service} injoignable : {err}"}, 502)
    if echange is not None:
        echange.statut = amont.status

    async def flux():
        try:
            async for morceau in amont.content.iter_any():
                if echange is not None:
                    echange.recoit(morceau)
                yield morceau
        finally:  # aussi quand opencode abandonne la requête
            amont.release()
            if echange is not None:
                echange.termine()

    return StreamingResponse(
        flux(),
        status_code=amont.status,
        headers={k: v for k, v in amont.headers.items() if k.lower() not in SAUTE},
    )


# ---------------------------------------------------------------- interface

ONGLETS = {"envoye": "➡ Envoyé au modèle", "recu": "⬅ Reçu du modèle"}
CSS = """
.q-expansion-item.nouveau { border-left: 4px solid var(--q-primary); }
.q-expansion-item.deja { opacity: .75; }
.q-expansion-item.trouve { background: #fff6c4; }
.nicegui-markdown p { margin: .3em 0; }
.nicegui-markdown h1 { font-size: 1.5rem; line-height: 2rem; margin: .4em 0; }
.nicegui-markdown h2 { font-size: 1.2rem; line-height: 1.6rem; margin: .8em 0 .3em; font-weight: 500; }
.nicegui-markdown pre { white-space: pre-wrap; }
"""


def md(texte: str = "") -> ui.markdown:
    """Markdown où « mk_test_123 » reste tel quel (pas d'italique avec _)."""
    return ui.markdown(texte, extras=["fenced-code-blocks", "tables", "code-friendly"])


def affiche_envoye(e: Echange, tout: bool, terme: str) -> None:
    """Le corps de la requête, champ par champ ; un bloc dépliable par message/outil."""
    messages = e.req.get("messages", [])
    outils = e.req.get("tools", [])

    def trouve(x) -> bool:
        return bool(terme) and terme in json.dumps(x, ensure_ascii=False).lower()

    md(
        f"# ➡ Envoyé à {e.service}\n\n`POST {e.url}`\n\n"
        f"## model\n\n`{e.req.get('model', '').partition(':')[2]}`\n\n"
        f"## messages ({len(messages)})"
    ).classes("w-full")
    for i, m in enumerate(messages, 1):
        nouveau = i > e.deja
        texte = texte_message(m)
        appels = [c["function"]["name"] for c in m.get("tool_calls") or []]
        titre = (
            f"{i} · {m['role']} · {'nouveau' if nouveau else 'déjà envoyé'}"
            f" · {nb(len(texte))} caractères"
        )
        resume = apercu(texte) or ("appel " + ", ".join(appels) if appels else "")
        classe = ("nouveau" if nouveau else "deja") + (" trouve" if trouve(m) else "")
        with (
            ui.expansion(titre, caption=resume, value=tout or nouveau or trouve(m))
            .classes(f"w-full {classe}")
            .props("dense")
        ):
            md(corps_message(m)).classes("w-full")

    titre = f"## tools ({len(outils)})"
    if outils and e.outils_identiques:
        titre += "\n\n*identiques à ceux de la requête précédente*"
    md(titre).classes("w-full")
    for t in outils:
        f = t.get("function", {})
        classe = ("deja" if e.outils_identiques else "nouveau") + (
            " trouve" if trouve(t) else ""
        )
        with (
            ui.expansion(
                signature(f),
                caption=apercu(f.get("description", ""), 120),
                value=tout or trouve(t),
            )
            .classes(f"w-full {classe}")
            .props("dense")
        ):
            md(visible(f.get("description", ""))).classes("w-full")
            ui.code(
                json.dumps(f.get("parameters", {}), indent=2, ensure_ascii=False),
                language="json",
            ).classes("w-full")

    autres = {k: v for k, v in e.req.items() if k not in ("model", "messages", "tools")}
    for k, v in autres.items():
        md(f"## {k}\n\n`{json.dumps(v, ensure_ascii=False)}`")


class Vue:
    """La page d'un navigateur : liste des requêtes à gauche, détail à droite."""

    def __init__(self) -> None:
        # la dernière requête est affichée dès l'ouverture
        self.courant: int | None = max(espion.echanges, default=None)
        self.version = espion.version
        self.vu = None  # (requête, version) affichée dans l'onglet reçu
        self.largeur = 28  # de la liste, avant qu'on la replie
        # une ligne par requête, créée une fois puis mise à jour sur place (la refaire
        # à chaque morceau reçu ferait clignoter la liste)
        self.lignes: dict[int, tuple[ui.item, ui.label]] = {}
        self.affiches: list[tuple] = []  # ce qui est dans la liste, dans l'ordre

        ui.add_css(CSS)
        self.entete()
        with ui.splitter(value=self.largeur, limits=(0, 60)).classes(
            "w-full h-[calc(100vh-70px)]"
        ) as self.cote:
            with self.cote.before:
                self.vide = ui.label().classes("p-4 text-grey")
                self.liste = ui.list().props("dense separator").classes("w-full")
            with self.cote.after:
                self.detail()
        ui.keyboard(on_key=self.touche, ignore=["input", "select", "textarea"])
        ui.timer(0.3, self.tique)
        self.met_a_jour_liste()
        self.met_a_jour_recu()

    def entete(self) -> None:
        with ui.header().classes("items-center gap-4 py-1"):
            ui.button(icon="menu", on_click=self.bascule_liste).props(
                "flat round dense color=white"
            ).tooltip("Replier ou déplier la liste (l)")
            ui.label("Proxy espion").classes("text-h6")
            with ui.label(
                f"localhost:{espion.port}/v1 → {', '.join(espion.amonts)}"
            ).classes("text-caption"):
                ui.tooltip(", ".join(f"{s} : {u}" for s, u in espion.amonts.items()))
            if sans_cle := [s for s in espion.amonts if not espion.cles.get(s)]:
                ui.label(f"sans clé : {', '.join(sans_cle)}").classes(
                    "text-caption text-weight-bold"
                )
            ui.space()
            self.recherche = (
                ui.input(placeholder="Chercher (ex. mk_test_)")
                .props("dense dark clearable debounce=300")
                .on_value_change(self.cherche)
            )
            ui.button("Session", icon="flag", on_click=self.demande_session).props(
                "flat color=white"
            ).tooltip("Commencer une nouvelle session (n)")
            self.suivre = ui.switch("Suivre", value=True).props("dark color=white")
            self.tout = ui.switch("Tout déplier").props("dark color=white")
            self.tout.on_value_change(lambda: self.envoye.refresh())
            ui.button("Vider", icon="delete_sweep", on_click=self.vider).props(
                "flat color=white"
            )

    def detail(self) -> None:
        with ui.tabs().classes("w-full").props("align=left dense") as self.onglets:
            for cle, titre in ONGLETS.items():
                ui.tab(cle, label=titre)
        with ui.tab_panels(self.onglets, value="envoye").classes(
            "w-full h-[calc(100%-40px)]"
        ):
            with (
                ui.tab_panel("envoye").classes("p-0"),
                ui.scroll_area().classes("w-full h-full"),
            ):
                self.envoye()
            with (
                ui.tab_panel("recu").classes("p-0"),
                ui.scroll_area().classes("w-full h-full"),
            ):
                self.recu = md().classes("w-full p-2")

    @ui.refreshable_method
    def envoye(self) -> None:
        e = espion.echanges.get(self.courant)
        if e is None:
            md(
                f"En attente de requêtes sur `http://localhost:{espion.port}/v1`.\n\n"
                f"Journal : `{JOURNAL}`"
            )
        else:
            affiche_envoye(e, self.tout.value, self.terme)

    @property
    def terme(self) -> str:
        return (self.recherche.value or "").strip().lower()

    def visibles(self) -> list[Echange]:
        return [e for e in espion.echanges.values() if e.contient(self.terme)]

    # -- actions

    def choisit(self, num: int | None) -> None:
        self.courant = num
        self.met_a_jour_liste()
        self.envoye.refresh()
        self.met_a_jour_recu(force=True)

    def cherche(self) -> None:
        visibles = [e.num for e in self.visibles()]
        if self.courant not in visibles:
            self.courant = visibles[-1] if visibles else None
            self.met_a_jour_recu(force=True)
        self.met_a_jour_liste()
        self.envoye.refresh()

    def demande_session(self) -> None:
        """Demande le nom de la nouvelle session."""

        def valide() -> None:
            espion.nouvelle_session(nom.value.strip() or defaut)
            dialogue.close()

        defaut = f"Session {len(espion.sessions) + 1}"
        with ui.dialog() as dialogue, ui.card():
            ui.label("Nouvelle session").classes("text-h6")
            ui.label("Les requêtes suivantes seront regroupées sous ce nom.")
            nom = (
                ui.input("Nom", placeholder=defaut).props("autofocus").classes("w-full")
            )
            nom.on("keydown.enter", valide)
            with ui.row().classes("w-full justify-end"):
                ui.button("Annuler", on_click=dialogue.close).props("flat")
                ui.button("Commencer", on_click=valide)
        dialogue.on("hide", dialogue.delete)
        dialogue.open()

    def vider(self) -> None:
        espion.vider()
        self.choisit(None)
        ui.notify("Liste vidée (le journal est conservé)")

    def bascule_liste(self) -> None:
        """Replie ou déplie la liste des requêtes."""
        if self.cote.value > 0:
            self.largeur = self.cote.value
            self.cote.set_value(0)
        else:
            self.cote.set_value(self.largeur)

    def touche(self, ev) -> None:
        if not ev.action.keydown:
            return
        k = ev.key.name
        if k in ("1", "2"):
            self.onglets.set_value(list(ONGLETS)[int(k) - 1])
        elif k == "t":
            self.tout.set_value(not self.tout.value)
        elif k == "s":
            self.suivre.set_value(not self.suivre.value)
        elif k == "l":
            self.bascule_liste()
        elif k == "n":
            self.demande_session()
        elif k in ("ArrowUp", "ArrowDown", "j", "k"):
            nums = [e.num for e in self.visibles()]
            if nums:
                i = nums.index(self.courant) if self.courant in nums else len(nums)
                i += 1 if k in ("ArrowDown", "j") else -1
                self.choisit(nums[max(0, min(i, len(nums) - 1))])

    # -- mises à jour

    def tique(self) -> None:
        if espion.version == self.version:
            return
        self.version = espion.version
        if self.courant not in espion.echanges:
            self.courant = None
        derniers = self.visibles()
        if self.suivre.value and derniers and derniers[-1].num != self.courant:
            self.choisit(derniers[-1].num)
        else:
            self.met_a_jour_liste()
            self.met_a_jour_recu()

    def met_a_jour_recu(self, force: bool = False) -> None:
        e = espion.echanges.get(self.courant)
        vu = (e.num, e.version) if e else None
        if force or vu != self.vu:
            self.vu = vu
            self.recu.set_content(e.recu() if e else "")

    def ajoute_ligne(self, e: Echange) -> None:
        n = len(e.req.get("messages", []))
        outils = "" if e.req.get("tools") else " · sans outils"
        with self.liste, ui.item(on_click=lambda: self.choisit(e.num)) as item:
            item.props("clickable")
            with ui.item_section():
                ui.item_label(f"{e.num:03d} {e.req.get('model')}")
                ui.item_label(f"{n} msg{outils}").props("caption")
            with ui.item_section().props("side"):
                self.lignes[e.num] = (item, ui.label().classes("text-caption"))

    def met_a_jour_liste(self) -> None:
        """Ajoute les nouvelles sessions et requêtes, met à jour l'état des autres."""
        nums = [e.num for e in self.visibles()]
        voulu = sorted(
            [(n, 0, nom) for n, nom in espion.sessions] + [(n, 1, "") for n in nums]
        )
        if voulu[: len(self.affiches)] != self.affiches:
            self.liste.clear()  # recherche changée, ou liste vidée
            self.lignes.clear()
            self.affiches = []
        for n, requete, nom in voulu[len(self.affiches) :]:
            if requete:
                self.ajoute_ligne(espion.echanges[n])
            else:
                with self.liste:
                    ui.item_label(nom).props("header").classes(
                        "text-weight-bold text-primary bg-blue-1"
                    )
        self.affiches = voulu
        for num, (item, label) in self.lignes.items():
            texte, couleur = espion.echanges[num].etat
            if label.text != texte:
                label.set_text(texte)
                label.classes(replace=f"text-caption text-{couleur}")
            if ("active" in item.props) != (num == self.courant):
                if num == self.courant:
                    item.props("active")
                else:
                    item.props(remove="active")
        if not espion.echanges:
            self.vide.set_text("En attente de requêtes…")
        else:
            self.vide.set_text("Aucune requête ne correspond.")
        self.vide.set_visibility(not nums)


@ui.page("/")
def page() -> None:
    Vue()


# ---------------------------------------------------------------- démarrage


def cle(nom: str, amont: dict) -> tuple[str, str]:
    """La clé d'un amont, et d'où elle vient (pour « list »).

    Dans l'ordre : la variable d'environnement donnée par « add --key-env », sinon
    NOM_API_KEY, sinon la clé du fournisseur NOM dans la configuration d'opencode.
    """
    var = amont.get("key_env") or re.sub(r"\W", "_", nom).upper() + "_API_KEY"
    if os.environ.get(var):
        return os.environ[var], f"${var}"
    try:
        conf = json.loads(opencode_global_config().read_text())
        valeur = conf["provider"][nom]["options"]["apiKey"]
    except (OSError, ValueError, KeyError, TypeError):
        return "", f"none (${var} not set)"
    if m := re.fullmatch(r"\{env:(\w+)\}", valeur):
        return os.environ.get(m[1], ""), f"${m[1]} (from opencode config)"
    return valeur, "opencode config"


def opencode_global_config() -> Path:
    return config_home() / "opencode" / "opencode.json"


def config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))


# ---------------------------------------------------------------- upstreams config
# {"upstreams": {"NAME": {"url": "https://…/v1", "key_env": "VAR" (optional)}}}


def config_path(args: argparse.Namespace) -> Path:
    if args.config:
        return Path(args.config).expanduser()
    return config_home() / "llm-api-spy-proxy" / "config.json"


def load_upstreams(args: argparse.Namespace) -> dict[str, dict]:
    path = config_path(args)
    if not path.exists():
        return {}
    return json.loads(path.read_text()).get("upstreams", {})


def save_upstreams(args: argparse.Namespace, upstreams: dict[str, dict]) -> None:
    path = config_path(args)
    config = json.loads(path.read_text()) if path.exists() else {}
    config["upstreams"] = upstreams
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")


def needs_upstreams(args: argparse.Namespace) -> dict[str, dict] | None:
    """The configured upstreams, or None (with a message) when there are none."""
    upstreams = load_upstreams(args)
    if not upstreams:
        sys.stderr.write(
            f"No upstream API in {config_path(args)}. Add one first, e.g.\n"
            "  proxy.py add ollama http://localhost:11434/v1\n"
            "  proxy.py add openai https://api.openai.com/v1\n"
        )
        return None
    return upstreams


def add(args: argparse.Namespace) -> int:
    if ":" in args.name or not args.name:
        sys.stderr.write("The name cannot contain ':' (it is the model prefix).\n")
        return 1
    upstreams = load_upstreams(args)
    action = "Updated" if args.name in upstreams else "Added"
    upstreams[args.name] = {"url": args.url.rstrip("/")}
    if args.key_env:
        upstreams[args.name]["key_env"] = args.key_env
    save_upstreams(args, upstreams)
    _, source = cle(args.name, upstreams[args.name])
    sys.stdout.write(
        f"{action} {args.name} -> {upstreams[args.name]['url']} "
        f"in {config_path(args)} (key: {source})\n"
    )
    return 0


def rm(args: argparse.Namespace) -> int:
    upstreams = load_upstreams(args)
    missing = [n for n in args.names if n not in upstreams]
    if missing:
        sys.stderr.write(f"Unknown upstream(s): {', '.join(missing)}\n")
        return 1
    for name in args.names:
        del upstreams[name]
    save_upstreams(args, upstreams)
    sys.stdout.write(f"Removed {', '.join(args.names)} from {config_path(args)}\n")
    return 0


def list_(args: argparse.Namespace) -> int:
    upstreams = load_upstreams(args)
    sys.stdout.write(f"# {config_path(args)}\n")
    if not upstreams:
        sys.stdout.write("(no upstream: see 'proxy.py add -h')\n")
    for name, amont in upstreams.items():
        _, source = cle(name, amont)
        sys.stdout.write(f"{name}\t{amont['url']}\tkey: {source}\n")
    return 0


# ---------------------------------------------------------------- serve


async def ouvre_session() -> None:
    espion.client = ClientSession(
        timeout=ClientTimeout(total=600), auto_decompress=True
    )


async def ferme_session() -> None:
    await espion.client.close()


def serve(args: argparse.Namespace) -> int:
    global espion
    upstreams = needs_upstreams(args)
    if upstreams is None:
        return 1
    espion = Espion(
        {n: a["url"] for n, a in upstreams.items()},
        args.port,
        {n: cle(n, a)[0] for n, a in upstreams.items()},
    )
    app.on_startup(ouvre_session)
    app.on_shutdown(ferme_session)
    ui.run(
        host="127.0.0.1",
        port=args.port,
        title="Proxy espion",
        language="fr",
        reload=False,
        show=not args.no_browser,
        show_welcome_message=False,
        # pas de compression : le proxy doit relayer chaque morceau tout de suite
        gzip_middleware_factory=None,
    )
    return 0


# ---------------------------------------------------------------- opencode config

OPENCODE_SCHEMA = "https://opencode.ai/config.json"
# Model types (when an API gives one) that can chat
CHAT_TYPES = {"text-generation", "image-text-to-text"}


def get_json(url: str, key: str = "") -> dict:
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def ollama_capabilities(url: str) -> dict[str, list[str]] | None:
    """Model capabilities from Ollama's own API (/api/tags), if the upstream is Ollama.

    Ollama's OpenAI-compatible /v1/models does not tell chat models from embedding
    models, but /api/tags does (capabilities: completion, tools, embedding…).
    """
    root = url.removesuffix("/v1")
    try:
        tags = get_json(root + "/api/tags")
        return {m["name"]: m["capabilities"] for m in tags["models"]}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def discover_models(upstreams: dict[str, dict]) -> list[str]:
    """Chat models of every upstream (GET /models), with their prefix."""
    models = []
    for name, amont in upstreams.items():
        try:
            data = get_json(amont["url"] + "/models", cle(name, amont)[0])
        except (OSError, ValueError) as err:
            sys.stderr.write(f"{name} ({amont['url']}) not reachable, skipped: {err}\n")
            continue
        ollama = ollama_capabilities(amont["url"])
        for m in data.get("data", []):
            if ollama is not None and m["id"] in ollama:
                capabilities = ollama[m["id"]]
                if "completion" not in capabilities:
                    continue
                if "tools" not in capabilities:
                    sys.stderr.write(
                        f"Note: {name}:{m['id']} cannot call tools "
                        "(agents will not be able to use it fully)\n"
                    )
            # some APIs (e.g. Albert) give a type, and list embedding, audio… models
            elif m.get("type", "text-generation") not in CHAT_TYPES:
                continue
            models.append(f"{name}:{m['id']}")
    return models


def opencode_config_path(args: argparse.Namespace) -> Path:
    if args.file:
        return Path(args.file).expanduser()
    if args.project is not None:
        return Path(args.project).expanduser() / "opencode.json"
    return opencode_global_config()


def opencode(args: argparse.Namespace) -> int:
    """Add (or update) a provider that goes through the proxy in an opencode config."""
    upstreams = needs_upstreams(args)
    if upstreams is None:
        return 1
    path = opencode_config_path(args)
    before = path.read_text() if path.exists() else ""
    try:
        config = json.loads(before) if before.strip() else {"$schema": OPENCODE_SCHEMA}
    except ValueError as err:
        sys.stderr.write(
            f"{path} is not plain JSON ({err}); comments are not supported, "
            "edit it by hand.\n"
        )
        return 1

    models = args.model or discover_models(upstreams)
    if not models:
        sys.stderr.write("No model to add: give some with --model.\n")
        return 1
    bad = [m for m in models if m.partition(":")[0] not in upstreams]
    if bad:
        prefixes = ", ".join(f"{n}:" for n in upstreams)
        sys.stderr.write(f"Models must start with {prefixes}; got {bad}\n")
        return 1

    config.setdefault("provider", {})[args.provider] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Via the spy proxy",
        "options": {
            "baseURL": f"http://localhost:{args.port}/v1",
            # the proxy adds the real API keys itself
            "apiKey": "added-by-the-proxy",
        },
        "models": {m: {"name": f"{m} (spy)"} for m in sorted(models)},
    }
    after = json.dumps(config, indent=2, ensure_ascii=False) + "\n"

    if after == before:
        sys.stdout.write(f"{path} is already up to date.\n")
        return 0
    sys.stdout.writelines(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"{path} (current)",
            tofile=f"{path} (new)",
        )
    )
    if not args.apply:
        sys.stdout.write(f"\nDry run: rerun with --apply to write {path}\n")
        return 0
    if before:
        backup = path.with_name(path.name + ".bak")
        backup.write_text(before)
        sys.stdout.write(f"\nBackup: {backup}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(after)
    sys.stdout.write(f"Written: {path}\n")
    return 0


# ---------------------------------------------------------------- command line

COMMANDS = ("serve", "add", "list", "rm", "opencode")


def parse_args(argv: list[str]) -> argparse.Namespace:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        metavar="PATH",
        help="the proxy's config file, which lists the upstream APIs "
        "(default: ~/.config/llm-api-spy-proxy/config.json)",
    )
    port = argparse.ArgumentParser(add_help=False)
    port.add_argument(
        "--port",
        type=int,
        default=8765,
        help="port of the proxy and its UI (default: %(default)s)",
    )

    p = argparse.ArgumentParser(
        description="Spy proxy for OpenAI-compatible LLM APIs: shows what an agent "
        "sends to the model. Upstream APIs are added with 'add'; a model named "
        "NAME:model goes to the upstream NAME.",
        epilog="Without a command, runs 'serve'.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser(
        "serve", parents=[common, port], help="run the proxy and its web UI (default)"
    )
    s.add_argument(
        "--no-browser", action="store_true", help="do not open the UI in a browser"
    )
    s.set_defaults(run=serve)

    a = sub.add_parser(
        "add",
        parents=[common],
        help="add (or update) an upstream API",
        description="Add (or update) an OpenAI-compatible upstream API. Models "
        "named NAME:model go to it. Its API key is read from the variable given "
        "with --key-env, else from NAME_API_KEY, else from opencode's global "
        "config (provider.NAME.options.apiKey). Keys are never stored.",
    )
    a.add_argument("name", metavar="NAME", help="e.g. openai, ollama")
    a.add_argument(
        "url",
        metavar="URL",
        help="base URL, the part before /chat/completions "
        "(e.g. https://api.openai.com/v1, http://localhost:11434/v1)",
    )
    a.add_argument("--key-env", metavar="VAR", help="variable holding the API key")
    a.set_defaults(run=add)

    ls = sub.add_parser(
        "list", parents=[common], help="list the upstream APIs and their keys"
    )
    ls.set_defaults(run=list_)

    r = sub.add_parser("rm", parents=[common], help="remove upstream APIs")
    r.add_argument("names", nargs="+", metavar="NAME")
    r.set_defaults(run=rm)

    o = sub.add_parser(
        "opencode",
        parents=[common, port],
        help="add a provider going through the proxy to an opencode config",
        description="Add a provider going through the proxy to an opencode "
        "configuration. Shows the change only (dry run) unless --apply is given.",
    )
    where = o.add_mutually_exclusive_group(required=True)
    where.add_argument(
        "--global",
        dest="global_",
        action="store_true",
        help="the global config (~/.config/opencode/opencode.json)",
    )
    where.add_argument(
        "--project",
        nargs="?",
        const=".",
        metavar="DIR",
        help="DIR/opencode.json (default DIR: current directory)",
    )
    where.add_argument("--file", metavar="PATH", help="any opencode.json file")
    o.add_argument(
        "--model",
        action="append",
        metavar="MODEL",
        help="model to add, as NAME:model, e.g. ollama:gemma4:26b "
        "(repeatable; default: every chat model found on the upstreams)",
    )
    o.add_argument(
        "--provider",
        default="espion",
        help="provider name in the config (default: %(default)s)",
    )
    o.add_argument(
        "--apply", action="store_true", help="write the file (default: dry run)"
    )
    o.set_defaults(run=opencode)

    if not argv or (argv[0] not in COMMANDS and argv[0] not in ("-h", "--help")):
        argv = ["serve", *argv]
    return p.parse_args(argv)


def main() -> None:
    args = parse_args(sys.argv[1:])
    sys.exit(args.run(args))


if __name__ == "__main__":
    main()
