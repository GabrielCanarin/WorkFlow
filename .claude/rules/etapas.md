---
paths:
  - "addons/**"
---

# Regra: Etapas (anatomia de um add-on)

Toda etapa em `addons/wf_<etapa>/` é uma extensão **independente e instalável sozinha**. Na dúvida, copie o padrão de `addons/wf_reference/`. O porquê está em `docs/pilares/01-uma-etapa-uma-extensao.md` e o contrato em `docs/pipeline.md`.

## Anatomia obrigatória

```text
addons/wf_<etapa>/
├── blender_manifest.toml       # identidade (manifest.md)
├── __init__.py                 # só register/unregister (registro.md)
├── properties.py               # configuração da etapa na Scene (properties.md)
├── core/                       # regra pura, sem bpy (core.md)
│   ├── __init__.py
│   ├── contract.py             # chaves do contrato entre etapas
│   └── <dominio>.py
├── services/                   # API de dados do Blender (services.md)
│   ├── __init__.py
│   └── <assunto>.py
├── operators/                  # um operator por arquivo (operators.md)
│   ├── __init__.py             # classes + register_classes_factory
│   └── <acao>.py
└── ui/                         # painéis e menus (ui.md)
    ├── __init__.py
    └── panel.py

tests/wf_<etapa>/
├── conftest.py                 # registra a etapa uma vez por sessão
├── test_<dominio>.py           # núcleo, sem cena
└── test_<acao>.py              # integração, pytest.mark.blender
```

`preferences.py` e pastas novas só quando houver uso concreto.

## Contrato entre etapas

- Etapa **nunca** importa outra etapa. A ligação é pelo arquivo `.blend`.
- Todo objeto produzido recebe `obj["wf_stage"] = "<etapa>"` e, quando houver, `obj["wf_source_image"]`.
- A saída vai para a coleção `WF <Etapa>` (ex.: `WF Reference`).
- A etapa seguinte encontra a entrada pelo `wf_stage` da anterior, nunca pelo nome do objeto.
- As chaves ficam em `core/contract.py` de cada etapa; `tests/test_contract.py` garante que todas usam os mesmos valores.
- Mudança no contrato é quebra: ADR, atualização de `docs/pipeline.md` e major no `version` de todas as etapas afetadas.

## Proibições

- Código compartilhado por import entre etapas. Se dois add-ons precisam da mesma função pequena, duplique e cubra com teste nos dois; se for grande, abra um ADR antes.
- Teste, fixture ou arquivo `.blend` dentro de `addons/` (iria para o zip).
- Etapa que depende de outra estar instalada para registrar.

## Pronta para publicar quando

- [ ] Suíte verde e ruff limpo
- [ ] Contrato aplicado na saída e testado
- [ ] `scripts/build.py wf_<etapa>` gera o zip
- [ ] Etapa listada em `docs/pipeline.md` e no `README.md`
