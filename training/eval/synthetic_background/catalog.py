"""Poly Haven (CC0) asset pools for the indoor scenes; fetch_assets.py downloads them.

Models are pivoted at the bottom centre of their imported bounds; layouts use the
footprints measured by measure_assets.py (the API dimensions can follow other axes).
Excluded: steel_frame_shelves_01 imports at 10x scale; dining_table's top is not flat (5.7 cm).
"""

# Floor / wall textures, tiled at their physical size.
FLOORS = ('wood_floor', 'laminate_floor_02', 'herringbone_parquet', 'rectangular_parquet',
          'plank_flooring_02', 'diagonal_parquet', 'floor_tiles_06', 'marble_01',
          'slate_floor_03', 'painted_concrete')
WALLS = ('beige_wall_001', 'white_plaster_02', 'plastered_wall_04', 'white_stucco',
         'painted_brick', 'plaster_grey_04', 'yellow_plaster', 'brick_wall_13')

# Flat-topped furniture that holds the hidden object.
SUPPORTS = ('WoodenTable_03', 'painted_wooden_table', 'round_wooden_table_02',
            'metal_office_desk', 'side_table_tall_01', 'modern_wooden_cabinet',
            'chinese_console_table', 'industrial_coffee_table', 'small_wooden_table_01')

# Solid hidden objects (no alpha-cut leaves, so depth and segmentation agree).
HIDDEN = ('ceramic_vase_01', 'ceramic_vase_02', 'ceramic_vase_04', 'antique_ceramic_vase_01',
          'brass_vase_01', 'brass_vase_02', 'metal_jug', 'jug_01', 'marble_bust_01',
          'concrete_cat_statue', 'brass_pot_01', 'horse_head')

# Context furniture by placement rule.
CONTEXT = {
    'wall': ('Sofa_01', 'sofa_02', 'sofa_03', 'painted_wooden_sofa', 'Shelf_01',
             'GothicCabinet_01', 'chinese_cabinet', 'painted_wooden_cabinet_02',
             'painted_wooden_shelves', 'drawer_cabinet',
             'ClassicConsole_01', 'GothicCommode_01', 'painted_wooden_cabinet'),
    'free': ('ArmChair_01', 'GreenChair_01', 'modern_arm_chair_01', 'mid_century_lounge_chair',
             'Rockingchair_01', 'dining_chair_02', 'painted_wooden_chair_01', 'SchoolChair_01',
             'gallinera_chair', 'bar_chair_round_01', 'CoffeeTable_01', 'coffee_table_round_01',
             'modern_coffee_table_01', 'gothic_coffee_table', 'side_table_01',
             'ClassicNightstand_01', 'painted_wooden_nightstand', 'Ottoman_01'),
    'plant': ('potted_plant_01', 'potted_plant_02'),
    'decor': ('fancy_picture_frame_01', 'fancy_picture_frame_02', 'hanging_picture_frame_01',
              'hanging_picture_frame_02', 'hanging_picture_frame_03'),
}

MODELS = tuple(dict.fromkeys(SUPPORTS + HIDDEN + sum(CONTEXT.values(), ())))
TEXTURES = FLOORS + WALLS
