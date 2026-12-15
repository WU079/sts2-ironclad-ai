"""CPU tensor packing for Spire Zero's value trainer on Windows."""

import json
import zlib

import numpy as np
import torch


def v_inputs(packed_tokens, index):
    tokens = [json.loads(zlib.decompress(row)) for row in packed_tokens]
    arrays = {}
    batch_size = len(tokens)

    def width(rows):
        return max(1, max(map(len, rows), default=0))

    def allocate(name, *shape, dtype=np.float32):
        array = np.zeros((batch_size, *shape), dtype=dtype)
        arrays[name] = array
        return array

    def ids(table, values):
        lookup = index[table]
        return [lookup.get(value, 0) for value in values]

    def bag(name, mask_name, table, rows):
        count = width(rows)
        values = allocate(name, count, dtype=np.int64)
        mask = allocate(mask_name, count)
        for i, row in enumerate(rows):
            values[i, :len(row)] = ids(table, row)
            mask[i, :len(row)] = 1
        return count

    def numbers(name, rows):
        values = allocate(name, width(rows))
        for i, row in enumerate(rows):
            values[i, :len(row)] = row

    def relic_data(prefix, values, statuses, count):
        numbers = allocate(prefix + "relic_values", count, 3)
        status = allocate(prefix + "relic_status", count, dtype=np.int64)
        for i, (row, labels) in enumerate(zip(values, statuses, strict=True)):
            if len(row) != len(labels):
                raise ValueError("Relic values and statuses have different lengths")
            for j, value in enumerate(row):
                numbers[i, j] = value
            status[i, :len(labels)] = ids("relic_status", labels)

    def cards(prefix, decks):
        count = width(decks)
        mod_count = width([card[2] for deck in decks for card in deck])
        name = allocate(prefix + "cards", count, dtype=np.int64)
        upgrade = allocate(prefix + "ups", count)
        mask = allocate(prefix + "card_mask", count)
        mods = allocate(prefix + "mods", count, mod_count, dtype=np.int64)
        mod_mask = allocate(prefix + "mod_mask", count, mod_count)
        amounts = allocate(prefix + "mod_amounts", count, mod_count)
        stats = allocate(prefix + "numbers", count, 3)
        for i, deck in enumerate(decks):
            name[i, :len(deck)] = ids("cards", [card[0] for card in deck])
            for j, (_, level, modifiers, mod_values, card_stats) in enumerate(deck):
                upgrade[i, j] = level
                mask[i, j] = 1
                mods[i, j, :len(modifiers)] = ids("modifiers", modifiers)
                mod_mask[i, j, :len(modifiers)] = 1
                amounts[i, j, :len(mod_values)] = mod_values
                stats[i, j] = card_stats

    def column(key):
        return [row[key] for row in tokens]

    cards("", column("cards"))
    for table, mask in (("relics", "relic_mask"), ("potions", "potion_mask"),
                        ("context", "context_mask"), ("map", "map_mask")):
        bag(table, mask, table, column(table))
    relic_data("", column("relic_values"), column("relic_status"), width(column("relics")))
    bag("held", "held_mask", "cards", column("held"))

    pending = [row.get("pending") or {} for row in tokens]

    def pending_column(key):
        return [row.get(key, []) for row in pending]

    cards("pend_", pending_column("cards"))
    bag("pending", "pending_mask", "pending", [[row["key"]] if row.get("key") is not None else [] for row in pending])
    count = bag("pend_relics", "pend_relic_mask", "relics", pending_column("relics"))
    relic_data("pend_", pending_column("relic_values"), pending_column("relic_status"), count)
    bag("pend_potions", "pend_potion_mask", "potions", pending_column("potions"))
    bag("pend_vars", "pend_var_mask", "event_vars", pending_column("numbers"))
    for field in ("cards_owned", "relics_owned", "potions_owned"):
        numbers("pend_" + field, pending_column(field))
    numbers("pend_var_values", pending_column("number_values"))
    return {name: torch.from_numpy(array) for name, array in arrays.items()}
