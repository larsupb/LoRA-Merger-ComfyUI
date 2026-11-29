# Исправленный форк LoRA-Merger-ComfyUI (для mergekit 0.1.5)

Это копия `LoRA-Merger-ComfyUI` v2.4.0, починенная под актуальный ComfyUI 0.41 и
`mergekit 0.1.5`. Оригинал в `EZ/MERGER/LoRA-Merger-ComfyUI-main` не тронут.

Установка: скопировать эту папку в `ComfyUI/custom_nodes/` и перезапустить ComfyUI.
Ставить ничего не нужно: `mergekit` и `lxml` уже стоят вместе с ComfyUI.

## Почему падал оригинал

```
ImportError: cannot import name 'REGISTERED_MERGE_METHODS' from 'mergekit.merge_methods'
```

В mergekit 0.1.5 переписали API: реестр стал функцией `registered_methods()`, задачные
классы (`GTATask`, `LinearMergeTask`, `SlerpTask`, `NuSlerpTask`, `KarcherMerge`,
`ModelStockMergeTask`) заменены спек-объектами и функциональным API `merge_tensors()`,
а у `WeightInfo` убраны поля `dtype` и `is_embed` (из-за них после первого фикса падал
уже pydantic-валидатор). Одной строкой это не лечится.

## Что изменено

| файл | изменение |
|---|---|
| `src/merge/algorithms.py` | убраны импорты задачных классов mergekit; GTA и SCE делегированы нативным реализациям из `gta.py` (они уже были в репозитории и повторяют математику mergekit); `linear` / `slerp` / `nuslerp` / `nearswap` идут через `mergekit.merge_methods.merge_tensors`; `karcher` и так был нативным — убран только мёртвый импорт |
| `src/merge/utils.py` | `WeightInfo(name=...)` без `dtype` (в 0.1.5 тип живёт на `GatherTensors`) |
| `src/lora_mergekit_merge.py` | то же для `WeightInfo` |
| `src/experimental/checkpoint_merge.py` | удалён: в папке нет `__init__.py`, файл никем не импортируется и целиком построен на исчезнувшем API |
| `tests/test_interp_delta_merge.py` | `WeightInfo(name=...)` |
| `tests/test_gta_parity.py` | удалён: его оракулом был `GTATask`, которого в 0.1.5 нет; сверка спарсификации с mergekit сохранена в `test_gta_sparsify.py` |

Поведение не менялось: GTA-семейство и SCE и раньше считались нативно на дельтах
(`gta.py` + `merged_delta_to_lora`), а интерполяционные режимы идут теми же методами
mergekit — просто через их новую точку входа.

## Ограничения, которые появились из-за самого mergekit

* **NuSlerp — ровно два LoRA.** В 0.1.5 контракт метода `max_non_base=2`, N-входового
  варианта больше нет. На 3+ входах узел теперь падает с явным сообщением.
* **`int8_mask`** в GTA-режимах принимается ради совместимости настроек, но на дельтах
  не используется (так было и до фикса: нативный `gta_merge` этого аргумента не имеет).

## Проверка

`tests/` — 13 standalone-тестов и часть требует pytest (в venv ComfyUI его нет).
Прогон на реальном ComfyUI 0.41 + torch 2.14:

```
ok  test_interp_integration.py      3/3   (slerp/nuslerp/karcher/nearswap через настоящий узел)
ok  test_interp_fidelity.py         1/1
ok  test_interp_delta_merge.py      5/5
ok  test_gta_merge.py               5/5
ok  test_gta_behavior.py            3/3
ok  test_gta_sparsify.py           12/12
ok  test_merge_node_names.py        6/6
ok  test_merger_vram_offload.py     ok
ok  test_blocks.py                  ok
--  test_decomposition / spectral_norm / types / utility / validation: нужен pytest
```

Сквозной прогон на трёх реальных MOSS-LoRA: весь файл целиком, 269 модулей,
`task_arithmetic` + `normalize=True` + `refactor_method="rSVD"` — собрано за 125 с на CPU,
0 нефинитных тензоров, ранг 32 у всех слоёв, отклонение от точного среднего дельт
0.0028% (mean) / 0.0078% (max). Остальные режимы проверены на подборке 13 модулей
(включая крупнейшие). Подробные замеры — в `EZ/MERGER/docs/LORA_MERGER_FIX.md`.
