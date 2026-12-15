import pandas as pd

from futurespace import card, catalog
from futurespace.pipeline.writer import write_catalog, write_dataset

NOW = pd.Timestamp("2026-12-15T12:00Z").to_pydatetime()


def test_card_documents_every_table_and_column(store):
    write_catalog(store, list(catalog.DATASETS), now=NOW)
    text = store.read(card.KEY).decode()
    for ds in catalog.DATASETS:
        assert f"### `{ds.id}`" in text
        for f in ds.fields:
            assert f"| `{f.name}` |" in text
        assert ds.source_url in text


def test_every_provider_has_its_terms_described():
    assert {ds.provider for ds in catalog.DATASETS} <= set(card.SOURCES)


def test_card_is_stable_and_lists_only_tables_with_data(store):
    write_catalog(store, list(catalog.DATASETS), now=NOW)
    first = store.read(card.KEY)
    assert "configs:" not in first.decode()  # nenhuma tabela com dados ainda

    kp = pd.DataFrame({"time": pd.to_datetime(["2026-12-15T00:00Z"]), "kp": [3.0], "a_running": [15], "station_count": [8]})
    write_dataset(store, catalog.get("kp"), kp, now=NOW)
    write_catalog(store, list(catalog.DATASETS), now=NOW)
    text = store.read(card.KEY).decode()
    front = text.split("---")[1]
    assert "- config_name: kp" in front and 'data_files: "parquet/kp/*.parquet"' in front
    assert "config_name: dst" not in front
    assert "license: other" in front and f"license_link: {card.LICENSE_KEY}" in front
    assert "- **Desde:** 2026-12-15" in text

    # Outra coleta sem tabela nova: a página não muda.
    write_catalog(store, list(catalog.DATASETS), now=pd.Timestamp("2026-12-15T13:00Z").to_pydatetime())
    assert store.read(card.KEY).decode() == text


def test_license_file_repeats_the_license_section(store):
    write_catalog(store, list(catalog.DATASETS), now=NOW)
    lic = store.read(card.LICENSE_KEY).decode()
    assert lic.startswith("# Future Space · licenças do dataset")
    assert "cada tabela segue a licença das suas fontes" in lic
    assert "| `omni-hourly` |" in lic


def test_project_tables_use_a_data_license_not_the_code_license():
    for ds in catalog.DATASETS:
        if ds.provider == "Future Space":
            assert ds.license.startswith("CC BY 4.0"), ds.id
