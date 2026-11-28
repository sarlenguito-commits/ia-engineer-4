import pytest
from fakes import FakePinecone

from setup_index import IndexSetupError, ensure_index


def test_crea_el_indice_serverless(client, settings):
    ensure_index(client, settings, 64)
    creado = client.created[0]
    assert (creado["name"], creado["dimension"], creado["metric"]) == ("ia-engineer-4", 64, "cosine")
    assert (creado["spec"].cloud, creado["spec"].region) == ("aws", "us-east-1")


def test_no_lo_crea_dos_veces(client, settings):
    primero = ensure_index(client, settings, 64)
    segundo = ensure_index(client, settings, 64)
    assert len(client.created) == 1
    assert primero is segundo


def test_dimension_distinta(client, settings):
    ensure_index(client, settings, 1536)
    with pytest.raises(IndexSetupError, match="dimensión 1536 .* produce 768"):
        ensure_index(client, settings, 768)


def test_metrica_distinta(client, settings):
    client.create_index(settings.index_name, 64, "euclidean", None)
    with pytest.raises(IndexSetupError, match="euclidean"):
        ensure_index(client, settings, 64)


def test_espera_hasta_que_este_listo(settings):
    client = FakePinecone(ready_after=3)
    ensure_index(client, settings, 64, pausa=0)
    assert client.describes == 4


def test_si_nunca_queda_listo(settings):
    client = FakePinecone(ready_after=10**9)
    with pytest.raises(IndexSetupError, match="no quedó listo"):
        ensure_index(client, settings, 64, timeout=0, pausa=0)
