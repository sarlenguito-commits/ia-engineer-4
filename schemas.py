from pydantic import BaseModel, ConfigDict, Field, ValidationError

LIMITES = {"ge": "mayor o igual a", "le": "menor o igual a", "gt": "mayor que", "lt": "menor que"}


class MetadataFragmento(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=512, pattern=r"^[A-Za-z0-9._#-]+$")
    fuente: str = Field(min_length=1)
    pagina: int = Field(ge=1)
    seccion: str = Field(min_length=1)
    categoria: str = Field(min_length=1)
    fragmento: int = Field(ge=0)
    modelo: str = Field(min_length=1)
    hash: str = Field(min_length=64, max_length=64)


class CasoGolden(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pregunta: str = Field(min_length=1)
    documento_id_esperado: str = Field(min_length=1)


def explicar_errores(error: ValidationError) -> str:
    mensajes = []
    for detalle in error.errors():
        campo = ".".join(str(parte) for parte in detalle["loc"])
        if detalle["type"] == "missing":
            mensajes.append(f"falta el campo {campo}")
        elif detalle["type"] == "extra_forbidden":
            mensajes.append(f"sobra el campo {campo}")
        elif detalle["type"] in ("int_parsing", "float_parsing"):
            mensajes.append(f"{campo} tiene que ser un número; se recibió {detalle['input']!r}")
        elif set(detalle.get("ctx", {})) & set(LIMITES):
            clave = next(k for k in detalle["ctx"] if k in LIMITES)
            mensajes.append(
                f"{campo} tiene que ser {LIMITES[clave]} {detalle['ctx'][clave]}; se recibió {detalle['input']!r}"
            )
        else:
            mensajes.append(f"{campo}: {detalle['msg'].removeprefix('Value error, ')}".removeprefix(": "))
    return "; ".join(mensajes)
