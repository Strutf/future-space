"""Página do dataset no Hugging Face (README.md) e LICENSE.md, gerados a partir do catálogo.

São regravados junto com o catálogo, a cada coleta, mas só quando o texto muda. Trazem apenas
informação estável (o início de cada tabela, não o fim), para não mudarem a cada hora.

Cada tabela segue a licença das suas fontes (campo `license` do catálogo); não existe uma
licença única para o dataset. Os termos de cada fonte estão em `SOURCES`.
"""

from __future__ import annotations

from futurespace.catalog import Dataset

REPO = "https://github.com/Strutf/future-space"
SITE = "https://future-space-six.vercel.app"
DOI = "10.5281/zenodo.24119038"
KEY = "README.md"
LICENSE_KEY = "LICENSE.md"

# Fontes, na ordem da seção de licenças.
SOURCES = {
    "NOAA Space Weather Prediction Center": (
        "Domínio público (governo dos EUA). Cite a NOAA SWPC como fonte."
    ),
    "NOAA SWPC, arquivo da NCEI": (
        "Domínio público (governo dos EUA). Cite a NOAA SWPC e a NCEI."
    ),
    "NASA GSFC SPDF (OMNIWeb), via CDAWeb HAPI": (
        "Domínio público (NASA). Cite King & Papitashvili (2005), doi:10.1029/2004JA010649."
    ),
    "GFZ German Research Centre for Geosciences": (
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite Matzka et al. (2021), "
        "doi:10.5880/Kp.0001."
    ),
    "WDC for Geomagnetism, Kyoto (via NOAA SWPC)": (
        "Uso científico livre, com citação ao World Data Center for Geomagnetism, Kyoto "
        "(doi:10.17593/14515-74000)."
    ),
    "SIDC / Observatório Real da Bélgica (CACTus)": (
        "Uso livre com citação: Robbrecht & Berghmans (2004), doi:10.1051/0004-6361:20041302."
    ),
    "Open-Meteo (modelos meteorológicos nacionais, best match)": (
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), com a atribuição \"Weather "
        "data by Open-Meteo.com\"; a API gratuita é só para uso não comercial."
    ),
    "Future Space": (
        "Calculado por este projeto, sob a licença [CC BY 4.0](https://creativecommons.org/licenses/"
        f"by/4.0/): uso livre, inclusive comercial, com citação ao projeto pelo DOI [{DOI}]"
        f"(https://doi.org/{DOI}). Cite também as fontes dos dados de entrada."
    ),
}

_STAGES = {
    "sun": "No Sol",
    "l1": "No espaço, no ponto L1 (1,5 milhão de km da Terra, na direção do Sol)",
    "orbit": "Na órbita da Terra",
    "ground": "No solo, onde o impacto é medido",
    "multi": "Várias etapas",
}
_PARTITION = {"day": "um arquivo por dia", "month": "um arquivo por mês", "year": "um arquivo por ano"}
_SCHEDULE = {
    "realtime": "coletada a cada hora pelo GitHub Actions",
    "daily": "coletada uma vez por dia",
    "derived": "calculada pelo projeto a cada coleta",
}
_TYPES = {"float": "número", "int": "inteiro", "str": "texto", "bool": "verdadeiro/falso", "time": "data e hora (UTC)"}


def _front_matter(datasets: list[Dataset], starts: dict[str, str | None]) -> str:
    # Licença "other": cada tabela tem a sua (ver LICENSE.md). É o que as ferramentas automáticas leem.
    lines = [
        "---",
        "pretty_name: Future Space",
        "license: other",
        "license_name: per-table-terms",
        f"license_link: {LICENSE_KEY}",
        "language:",
        "- pt",
        "tags:",
    ]
    tags = ("space-weather", "geomagnetic-storms", "kp-index", "dst-index", "solar-wind", "time-series")
    lines += [f"- {tag}" for tag in tags]
    # Uma configuração por tabela, para o visualizador do Hugging Face. Só as que já têm dados:
    # uma pasta vazia faz o visualizador acusar erro.
    with_data = [ds for ds in datasets if starts.get(ds.id)]
    if with_data:
        lines.append("configs:")
    for ds in with_data:
        lines += [f"- config_name: {ds.id}", f'  data_files: "parquet/{ds.id}/*.parquet"']
    return "\n".join([*lines, "---"])


def _table(ds: Dataset, start: str | None) -> str:
    out = [f"### `{ds.id}`: {ds.title}", "", ds.description, ""]
    out.append(f"- **Fonte:** {ds.provider} ({ds.source_url})")
    out.append(f"- **Cadência:** {ds.cadence}, {_SCHEDULE[ds.schedule]}")
    out.append(f"- **Desde:** {start[:10] if start else 'ainda sem dados'}")
    files = f"`parquet/{ds.id}/`, {_PARTITION[ds.partition]}"
    if not ds.json_partitions:
        files += " (só em Parquet)"
    out.append(f"- **Arquivos:** {files}")
    out.append(f"- **Chave (uma linha por):** {', '.join(f'`{k}`' for k in ds.key)}")
    out.append(f"- **Licença:** {ds.license}")
    if ds.notes:
        out.append(f"- **Atenção:** {ds.notes}")
    out += ["", "| Coluna | Tipo | Unidade | Descrição |", "|---|---|---|---|"]
    out += [f"| `{f.name}` | {_TYPES[f.type]} | {f.unit or ''} | {f.description} |" for f in ds.fields]
    return "\n".join(out)


def _section(heading: str, intro: str, group: list[Dataset], starts: dict[str, str | None]) -> str:
    head = f"## {heading}\n\n" + (f"{intro}\n\n" if intro else "")
    return head + "\n\n".join(_table(ds, starts.get(ds.id)) for ds in group)


def _tables(datasets: list[Dataset], starts: dict[str, str | None]) -> str:
    aurora = [ds for ds in datasets if ds.id.startswith("aurora-")]
    rest = [ds for ds in datasets if ds not in aurora]
    collected = [ds for ds in rest if ds.schedule != "derived"]
    sections = [
        _section(heading, "", group, starts)
        for stage, heading in _STAGES.items()
        if (group := [ds for ds in collected if ds.stage == stage])
    ]
    derived = [ds for ds in rest if ds.schedule == "derived"]
    if derived:
        intro = (
            "Calculadas pelo projeto a partir das tabelas acima: as previsões de Kp e Dst e a "
            "verificação delas contra o observado e contra a previsão oficial da NOAA."
        )
        sections.append(_section("Produzidas pelo projeto", intro, derived, starts))
    if aurora:
        intro = (
            "Componente experimental, separado da previsão de Kp e Dst: o mapa de probabilidade de "
            "aurora da NOAA, as nuvens previstas em 37 cidades e uma pontuação de visibilidade "
            "calculada pelo projeto (ainda não calibrada com observações)."
        )
        sections.append(_section("Aurora (experimental)", intro, aurora, starts))
    return "\n\n".join(sections)


def license_section(datasets: list[Dataset]) -> str:
    """Seção "Licenças e fontes", igual no README.md e no LICENSE.md."""
    used = [name for name in SOURCES if any(ds.provider == name for ds in datasets)]
    out = [
        "## Licenças e fontes",
        "",
        (
            "Este dataset junta dados de fontes diferentes, e **cada tabela segue a licença das "
            "suas fontes**. Não existe uma licença única para tudo."
        ),
        "",
    ]
    out += [f"- **{name}:** {SOURCES[name]}" for name in used]
    out += ["", "| Tabela | Fonte | Licença |", "|---|---|---|"]
    out += [f"| `{ds.id}` | {ds.provider} | {ds.license} |" for ds in datasets]
    out += [
        "",
        "Outros arquivos do dataset:",
        "",
        (
            "- `models/`: modelos treinados (`bundle.joblib`), o registro de cada treino "
            "(`report.json`) e o índice das versões (`index.json`), sob a licença MIT do código."
        ),
        (
            "- `research/aurora/`: material da pesquisa de calibração da aurora. Inclui imagens "
            "das câmeras all-sky THEMIS (NASA, com os créditos pedidos pela missão: NASA contract "
            "NAS5-02099, V. Angelopoulos; S. Mende e E. Donovan pelas câmeras) e a classificação "
            "de nuvens da Universidade de Calgary (projeto AuroraX; cite Donovan, Spanswick & "
            "Chaddock (2020), doi:10.5281/zenodo.16583709)."
        ),
        "",
        f"O código do projeto (coleta, modelos, API e site) está sob a licença MIT, no [repositório]({REPO}).",
        "",
        (
            "Os dados e as previsões são fornecidos como estão, sem garantia de exatidão ou de "
            "disponibilidade. **As previsões são experimentais: para decisões reais, use a "
            "[NOAA SWPC](https://www.swpc.noaa.gov/).**"
        ),
    ]
    return "\n".join(out)


def render(datasets: list[Dataset], starts: dict[str, str | None]) -> str:
    """Texto do README.md. `starts` traz o início da cobertura de cada tabela (ou None)."""
    return f"""{_front_matter(datasets, starts)}

# Future Space

[![DOI](https://zenodo.org/badge/DOI/{DOI}.svg)](https://doi.org/{DOI})

*Open space-weather data and experimental machine-learning forecasts of geomagnetic storms
(Kp and Dst). The documentation below is in Portuguese.*

Dados abertos de **clima espacial** reunidos de várias fontes (NOAA SWPC, NASA OMNI, GFZ
Potsdam, WDC Kyoto, SIDC/CACTus e o arquivo de previsões da NCEI), padronizados num formato
comum e atualizados de hora em hora. Também traz as **previsões experimentais** dos índices
geomagnéticos Kp e Dst feitas pelos modelos do projeto e a verificação delas contra o observado.

- **Autor:** Victor Miranda Florido (Universidade Federal Fluminense), ORCID
  [0009-0002-4580-2122](https://orcid.org/0009-0002-4580-2122)
- **Código, metodologia e resultados:** [repositório no GitHub]({REPO})
- **Site e API:** [{SITE}]({SITE}) (documentação da API em [/docs]({SITE}/docs))

## Como usar

Cada tabela é uma pasta de arquivos Parquet. Toda tabela tem uma coluna `time`, em UTC, que
define a partição e a ordenação.

```python
import pandas as pd  # requer pandas, pyarrow e huggingface_hub

omni = pd.read_parquet("hf://datasets/Strutf/future-space/parquet/omni-hourly/")
kp = pd.read_parquet("hf://datasets/Strutf/future-space/parquet/kp-gfz/")
```

Arquivos em JSON, lidos pela API e pelo site:

- `json/<tabela>/<partição>.json`: os mesmos dados, por partição (exceto as tabelas grandes,
  que ficam só em Parquet);
- `json/<tabela>/manifest.json`: partições existentes e cobertura;
- `json/<tabela>/latest.json`: últimos valores;
- `json/catalog.json`: este catálogo, em formato de máquina.

Para consultas pontuais, a [API]({SITE}/docs) devolve intervalos em JSON ou CSV.

As tabelas estão organizadas pela etapa de uma tempestade solar: o que acontece no Sol, o
vento solar a caminho da Terra (medido no ponto L1), a órbita da Terra e o efeito medido no
solo.

{_tables(datasets, starts)}

{license_section(datasets)}

## Como citar

FLORIDO, V. M. **Future Space: previsão experimental de tempestades geomagnéticas com IA**.
[S. l.]: Zenodo, 2026. Software. DOI: {DOI}.

```bibtex
@software{{florido_future_space_2026,
  author    = {{Florido, Victor Miranda}},
  title     = {{Future Space: previsão experimental de tempestades geomagnéticas com IA}},
  year      = {{2026}},
  publisher = {{Zenodo}},
  doi       = {{{DOI}}},
  url       = {{{REPO}}}
}}
```

Ao usar uma tabela, cite também a fonte original indicada nela.
"""


def render_license(datasets: list[Dataset]) -> str:
    """Texto do LICENSE.md (o mesmo da seção do README, para o link da licença)."""
    body = license_section(datasets).split("\n", 1)[1].lstrip()
    return f"# Future Space · licenças do dataset\n\n{body}\n"
