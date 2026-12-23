"""
鸟类类别中英文名称映射。

候选类别按优先级排列:前 16 个为首选训练类别,后面的作为备用,
以防 CUB-200-2011 中个别类别名称不匹配。实际使用的类别写入
data/bird.yaml,模型输出的 names 应与这里的 en 字段一致。
"""

# 每个候选:en = 模型中的英文类名,cub = CUB 原始类别名关键词,cn = 中文名
CANDIDATES = [
    # ===== 首选 16 类 =====
    {"en": "american_crow", "cub": "American_Crow", "cn": "美洲乌鸦"},
    {"en": "house_sparrow", "cub": "House_Sparrow", "cn": "家麻雀"},
    {"en": "blue_jay", "cub": "Blue_Jay", "cn": "蓝松鸦"},
    {"en": "cardinal", "cub": "Cardinal", "cn": "北美红雀"},
    {"en": "belted_kingfisher", "cub": "Belted_Kingfisher", "cn": "带鱼狗(翠鸟)"},
    {
        "en": "american_three_toed_woodpecker",
        "cub": "American_Three_toed_Woodpecker",
        "cn": "三趾啄木鸟",
    },
    {"en": "red_winged_blackbird", "cub": "Red_winged_Blackbird", "cn": "红翅黑鹂"},
    {"en": "dark_eyed_junco", "cub": "Dark_Eyed_Junco", "cn": "暗眼灯草鹀"},
    {"en": "indigo_bunting", "cub": "Indigo_Bunting", "cn": "靛蓝彩鹀"},
    {"en": "purple_finch", "cub": "Purple_Finch", "cn": "紫朱雀"},
    {"en": "northern_flicker", "cub": "Northern_Flicker", "cn": "北扑翅䴕"},
    {
        "en": "red_breasted_merganser",
        "cub": "Red_Breasted_Merganser",
        "cn": "红胸秋沙鸭",
    },
    {"en": "mallard", "cub": "Mallard", "cn": "绿头鸭"},
    {
        "en": "ruby_throated_hummingbird",
        "cub": "Ruby_Throated_Hummingbird",
        "cn": "红喉蜂鸟",
    },
    {"en": "barn_swallow", "cub": "Barn_Swallow", "cn": "家燕"},
    {"en": "american_goldfinch", "cub": "American_Goldfinch", "cn": "北美金翅雀"},
    # ===== 备用类别 =====
    {"en": "mourning_dove", "cub": "Mourning_Dove", "cn": "哀鸽"},  # CUB 中不存在,仅作备用
    {"en": "cedar_waxwing", "cub": "Cedar_Waxwing", "cn": "雪松太平鸟"},
    {"en": "baltimore_oriole", "cub": "Baltimore_Oriole", "cn": "巴尔的摩黄鹂"},
    {"en": "scarlet_tanager", "cub": "Scarlet_Tanager", "cn": "猩红丽唐纳雀"},
    {
        "en": "white_breasted_nuthatch",
        "cub": "White_breasted_Nuthatch",
        "cn": "白胸䴓",
    },
    {"en": "brown_pelican", "cub": "Brown_Pelican", "cn": "褐鹈鹕"},
    {"en": "canada_warbler", "cub": "Canada_Warbler", "cn": "加拿大林莺"},
    {"en": "yellow_warbler", "cub": "Yellow_Warbler", "cn": "黄林莺"},
    {"en": "downy_woodpecker", "cub": "Downy_Woodpecker", "cn": "绒啄木鸟"},
    {"en": "red_headed_woodpecker", "cub": "Red_Headed_Woodpecker", "cn": "红头啄木鸟"},
    {"en": "herring_gull", "cub": "Herring_Gull", "cn": "银鸥"},
    {"en": "ring_billed_gull", "cub": "Ring_billed_Gull", "cn": "环嘴鸥"},
    {"en": "common_tern", "cub": "Common_Tern", "cn": "普通燕鸥"},
    {"en": "forsters_tern", "cub": "Forsters_Tern", "cn": "福氏燕鸥"},
    {"en": "great_blue_heron", "cub": "Great_Blue_Heron", "cn": "大蓝鹭"},
    {"en": "green_heron", "cub": "Green_Heron", "cn": "绿鹭"},
    {"en": "snowy_egret", "cub": "Snowy_Egret", "cn": "雪鹭"},
    {"en": "osprey", "cub": "Osprey", "cn": "鹗"},
    {"en": "bald_eagle", "cub": "Bald_Eagle", "cn": "白头海雕"},
    {"en": "red_tailed_hawk", "cub": "Red_tailed_Hawk", "cn": "红尾鵟"},
    {"en": "peregrine_falcon", "cub": "Peregrine_Falcon", "cn": "游隼"},
    {"en": "barn_owl", "cub": "Barn_Owl", "cn": "仓鸮"},
    {"en": "great_grey_owl", "cub": "Great_Grey_Owl", "cn": "乌林鸮"},
]

# 实际训练类别数(优先从 CANDIDATES 中取前 N 个成功匹配的类别)
TARGET_CLASS_COUNT = 16

EN_TO_CN = {item["en"]: item["cn"] for item in CANDIDATES}


def to_cn(name, default=None):
    """把模型输出的英文类名转换为中文名,未知类别返回 default 或原名。"""
    if name is None:
        return default if default is not None else "未知"
    return EN_TO_CN.get(str(name), default if default is not None else str(name))


def format_label(name):
    """返回 '中文名 (english_name)' 形式的显示文本。"""
    name = str(name)
    cn = EN_TO_CN.get(name)
    return f"{cn} ({name})" if cn else name


def class_summary(names):
    """把一个 {id: english_name} 映射整理为可打印的中文列表。"""
    return [f"{idx}: {format_label(name)}" for idx, name in sorted(names.items())]
