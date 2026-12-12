# Criando uma etapa

O comando `/nova-etapa <nome>` faz este roteiro com a IA. Aqui está o raciocínio por trás de cada passo.

## 1. Defina entrada e saída

Antes de qualquer código, preencha a linha da etapa em `docs/pipeline.md`: o que ela recebe (qual `wf_stage`), o que entrega e em qual coleção. Se a resposta não couber numa linha, a etapa provavelmente são duas.

## 2. Crie a estrutura

Copie a anatomia de `.claude/rules/etapas.md`. O id é `wf_<nome>`, igual ao nome da pasta. Rode `uv run pytest tests/test_manifests.py tests/test_contract.py`: as políticas da coleção já validam a etapa nova.

## 3. Núcleo primeiro

Liste as decisões da etapa ("qual tamanho de textura?", "quais faces são triângulos ruins?") e escreva cada uma como função pura em `core/`, uma por ciclo de TDD.

## 4. Service

Escreva as funções que leem os datablocks de entrada, chamam o núcleo e gravam o resultado, sempre recebendo tudo por parâmetro e marcando a saída com o contrato.

## 5. Operator e configuração

Declare em `properties.py` o que o usuário ajusta. O operator lê essas propriedades, chama o service e reporta. Teste pela porta `bpy.ops.wf_<nome>.<acao>`, incluindo erros e a segunda execução.

## 6. Painel

Um painel na aba `WorkFlow` com as propriedades e o botão. Nenhuma lógica no `draw`.

## 7. Feche

- `uv run ruff check . && uv run ruff format --check . && uv run pytest`
- `uv run python scripts/build.py wf_<nome>` e teste manual no Blender
- Status atualizado em `docs/pipeline.md` e `README.md`
- `/review` e `/commit`
