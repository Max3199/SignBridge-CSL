"""
手语翻译（SLT）模块：中国手语 200 核心词 + 26 汉语指拼字母 Gloss 序列 -> 流畅自然汉语。

支持：
1. 全 200 词（66 单手 + 134 双手）完整孤立词自然语句映射与词性标注体系；
2. 连续汉语手指字母（A-Z）自动合拼，无缝兼容人名、地名与词表外生僻词；
3. 15 组高频连续手语句式模板 + 通用词性驱动（POS-driven）CSL 语序重排（OSV / SOV -> SVO）；
4. 否定句、疑问句（在哪里/可以...吗）、交通/饮食/携带动词补全、0~10 及百/千/万数词量词补全。
"""

from __future__ import annotations

import re
from typing import Any

_FS_LETTER_RE = re.compile(r"^[A-Z]$")

LEADING_POLITE = {
    "你好", "早安", "早上好", "晚上好", "请问", "对不起", "抱歉", "没关系", "打扰", "拜托", "欢迎", "感谢", "等一下",
}
TRAILING_POLITE = {
    "再见", "晚安", "谢谢", "不客气", "加油", "明白", "请坐", "恭喜", "祝福", "原谅",
}
TIME_WORDS = {"今天", "明天", "昨天", "现在"}
PRONOUNS = {"我", "你", "他", "我们", "朋友", "爸爸", "妈妈", "老师", "同学", "医生"}
NUMBERS = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千", "万"}
PLACES = {
    "医院", "家", "学校", "厕所", "餐厅", "车站", "地铁", "超市", "公司", "房间", "出口",
    "急诊", "药店", "银行", "电梯", "楼梯",
}
TRANSIT = {"高铁", "火车", "飞机", "出租车", "公交", "地铁"}
DRINKS = {"水", "喝茶", "咖啡"}
CARRY_ITEMS = {"雨伞", "钥匙", "眼镜", "手机", "电脑", "衣服", "水果", "快递", "外卖"}
OBJECTS = PLACES | TRANSIT | CARRY_ITEMS | {
    "水", "警察", "医生", "老师", "朋友", "钱", "时间", "太阳", "密码", "网络", "作业", "名字", "咖啡",
}
MODALS = {"需要", "喜欢", "爱", "可以", "不能"}
NEGATIONS = {"不能", "没有", "不同意", "不知道"}
ACTION_VERBS = {
    "吃饭", "学习", "帮助", "看书", "工作", "休息", "睡觉", "走路", "买东西", "吃药",
    "保护", "合作", "鼓掌", "去", "来", "停止", "坐下", "打电话", "写字", "看", "听",
    "说", "问", "拍照", "开门", "关门", "坚持", "认识", "介绍", "回答", "同意", "联系",
    "挂号", "报警", "点菜", "结账", "充电", "喝茶", "上课", "下课", "考试", "毕业",
    "面试", "开会", "加班", "寻找", "等待", "开始", "结束", "忘记", "记住",
}
SYMPTOMS = {"疼痛", "生病", "发烧", "头疼", "咳嗽", "肚子痛", "过敏", "饿", "渴", "累", "害怕", "生气", "担心", "紧张", "难过"}
WEATHER = {"下雨", "下雪", "冷", "热", "晴天", "太阳"}
DEGREE_ADJS = {"开心", "高兴", "大", "小", "快", "慢", "冷", "热", "舒服", "漂亮", "重要", "聪明", "便宜", "贵", "骄傲", "感动"}


class SignLanguageTranslator:
    """Compositional POS-driven 200-sign + 26-letter fingerspelling CSL -> Natural Chinese translator."""

    EXACT_PATTERNS: dict[tuple[str, ...], tuple[str, str]] = {
        ("你好", "请问", "医院", "在哪里"): (
            "你好，请问医院在哪里？",
            "识别为「礼貌问候 + 地点询问」结构，在问候语后分句并补全问号。",
        ),
        ("请问", "地铁", "出口", "在哪里"): (
            "请问，地铁出口在哪里？",
            "提取礼貌起首词「请问」，合并地点定中短语「地铁出口」并保留疑问语序。",
        ),
        ("请问", "厕所", "在哪里"): (
            "请问，洗手间在哪里？",
            "提取礼貌起首词「请问」，将日常公共场所问路转换为自然礼貌表达。",
        ),
        ("请问", "车站", "在哪里"): (
            "请问，车站在哪里？",
            "提取礼貌起首词「请问」，构成标准公共出行特指疑问句。",
        ),
        ("我", "需要", "帮助"): (
            "您好，我需要帮助。",
            "识别为标准「主语 + 需求动词 + 宾语」求助句式。",
        ),
        ("我", "疼痛", "需要", "医院"): (
            "我身体疼痛，需要去医院。",
            "补全「身体」与趋向动词「去」，使医疗求助表达更清晰。",
        ),
        ("今天", "我", "发烧", "需要", "医生"): (
            "今天我发烧了，需要找医生。",
            "识别为「时间 + 症状 + 就医需求」结构，补全助词「了」与动词「找」。",
        ),
        ("今天", "我", "发烧", "需要", "吃药"): (
            "今天我发烧了，需要吃药。",
            "识别为「时间状语 + 症状 + 医疗需求」句式，补全状态助词「了」。",
        ),
        ("我", "头疼", "需要", "急诊", "挂号"): (
            "我头疼，需要去急诊挂号。",
            "识别为医疗紧急就医句，在「需要 + 急诊」间补全趋向动词「去」。",
        ),
        ("早上好", "朋友", "欢迎", "请坐"): (
            "早上好，朋友，欢迎你，请坐！",
            "识别为多词连续社交迎客句，自动切分问候、称呼、欢迎与让座意群。",
        ),
        ("今天", "我", "学校", "看书", "学习"): (
            "今天我在学校看书学习。",
            "在地点词「学校」前补全介词「在」，符合汉语状语语序。",
        ),
        ("我们", "一起", "合作", "成功"): (
            "我们一起合作成功了！",
            "识别为双手协作叙事句，补全完成态助词「了」与感叹标点。",
        ),
        ("明天", "我们", "一起", "超市", "买东西"): (
            "明天我们一起去超市买东西。",
            "在「一起 + 超市」间补全趋向动词「去」，构成自然连动句。",
        ),
        ("请问", "可以", "点菜", "结账"): (
            "请问，可以点菜和结账吗？",
            "识别为礼貌服务请求句，并列动词间补全「和」并添加疑问助词「吗」。",
        ),
        ("今天", "公司", "开会", "加班"): (
            "今天在公司开会加班。",
            "在职场地点词「公司」前补全介词「在」，流畅衔接连动结构。",
        ),
        ("明天", "我", "车站", "高铁", "去"): (
            "明天我去车站坐高铁。",
            "将 CSL 动词后置语序「车站 高铁 去」重排为汉语连动句「去车站坐高铁」。",
        ),
        ("今天", "下雨", "冷", "小心"): (
            "今天下雨很冷，请注意小心！",
            "补全程度副词「很」与提醒动词「注意」，使天气关怀表达更自然。",
        ),
        ("明天", "下雪", "需要", "雨伞"): (
            "明天下雪了，需要带雨伞。",
            "为天气词补全助词「了」，在「需要 + 雨伞」间补全动词「带」。",
        ),
        ("爸爸", "妈妈", "我", "爱", "家"): (
            "爸爸妈妈，我爱我们的家！",
            "合并称呼语「爸爸妈妈」，在「家」前补全定语「我们的」。",
        ),
        ("感谢", "不客气", "晚安", "再见"): (
            "非常感谢。——不客气，晚安，再见！",
            "识别为对话应答与道别组合，按话轮添加分隔标点。",
        ),
        ("你好", "朋友", "欢迎"): (
            "你好，朋友，欢迎你！",
            "识别为单双手混合社交问候句，补全宾语「你」。",
        ),
        ("我", "看书", "学习", "加油"): (
            "我正在看书学习，加油！",
            "补全进行体副词「正在」，并在鼓励语「加油」前分句。",
        ),
        ("我", "明白", "合作", "成功"): (
            "我明白了，我们合作成功！",
            "为「明白」补全完成态「了」，后半句补全复数主语「我们」。",
        ),
        ("谢谢", "你", "再见"): (
            "谢谢你，再见！",
            "识别为连续社交礼貌短句，自动划分致谢与道别意群。",
        ),
        ("谢谢", "你", "不客气", "再见"): (
            "谢谢你。——不客气，再见！",
            "识别为礼貌对话应答序列，按话轮添加分隔标点。",
        ),
        ("对不起", "没关系"): (
            "对不起。——没关系。",
            "识别为道歉与回应对话组合。",
        ),
        ("我", "需要", "水"): (
            "我需要喝水。",
            "在「需要 + 水」间补全动词「喝」。",
        ),
        ("我", "爱", "你"): (
            "我爱你！",
            "标准主谓宾情感句，补全感叹标点。",
        ),
        ("我", "喜欢", "你"): (
            "我喜欢你！",
            "标准主谓宾情感句，补全感叹标点。",
        ),
        ("救命", "警察"): (
            "救命！请帮忙报警找警察！",
            "检测到高优先级紧急词组合，强化紧急呼救语气。",
        ),
    }

    SINGLE_MAP: dict[str, tuple[str, str]] = {
        # ---- 日常问候 (27) ----
        "你好": ("你好！", "单手语问候词，补全感叹标点。"),
        "早安": ("早安，祝你今天愉快！", "早间问候词补全温馨祝福。"),
        "早上好": ("早上好！", "双手晨间问候词。"),
        "晚上好": ("晚上好！", "双手晚间问候词。"),
        "晚安": ("晚安，好梦！", "双手晚间道别词。"),
        "谢谢": ("谢谢你！", "致谢词补全宾语「你」。"),
        "感谢": ("非常感谢你的帮助！", "双手正式致谢表达。"),
        "再见": ("再见！", "道别词。"),
        "对不起": ("对不起。", "致歉表达。"),
        "抱歉": ("非常抱歉，请见谅。", "双手礼貌致歉表达。"),
        "没关系": ("没关系。", "宽慰回应表达。"),
        "不客气": ("不客气！", "礼貌回应表达。"),
        "请问": ("请问一下。", "礼貌起首语补全语气词。"),
        "打扰": ("不好意思，打扰一下。", "双手礼貌开场词补全语境。"),
        "欢迎": ("热烈欢迎你！", "双手迎客问候。"),
        "朋友": ("你好，我的朋友！", "双手称呼词补全社交语境。"),
        "明白": ("我明白了。", "认知回应词补全主语与助词「了」。"),
        "拜托": ("拜托你了！", "双手恳请词补全宾语。"),
        "等一下": ("请稍等一下。", "双手礼貌示意词补全敬语。"),
        "请坐": ("请坐！", "双手礼貌让座表达。"),
        "不知道": ("我不太清楚，不知道。", "双手不确定表达补全主语。"),
        "认识": ("很高兴认识你！", "双手社交相识词补全常用问候。"),
        "名字": ("请问怎么称呼你的名字？", "双手社交词补全常用问句。"),
        "介绍": ("我来为你介绍一下。", "双手引荐动词补全主宾语。"),
        "回答": ("请回答一下这个问题。", "双手交流动词补全语境。"),
        "同意": ("我同意这个意见。", "双手赞同表达补全主宾语。"),
        "原谅": ("没关系，我原谅你了。", "双手和解词补全完整句。"),
        "联系": ("我们保持联系！", "双手沟通词补全完整句。"),

        # ---- 紧急求助 (29) ----
        "帮助": ("请帮帮我！", "求助词补全祈使句。"),
        "医院": ("我要去医院。", "医疗地点词补全主谓结构。"),
        "医生": ("请问医生在哪里？我需要看医生。", "双手医疗人员词补全就医语境。"),
        "警察": ("请帮忙找警察！", "紧急求助词补全语境。"),
        "危险": ("小心，有危险！", "警示词补全提醒短句。"),
        "疼痛": ("我觉得身体很疼痛。", "症状词补全主语与程度副词。"),
        "头疼": ("我有点头疼，不太舒服。", "双手症状词补全主语与感受。"),
        "咳嗽": ("我一直在咳嗽。", "双手症状词补全主语与副词。"),
        "肚子痛": ("我肚子痛，需要休息或就医。", "双手症状词补全就医语境。"),
        "过敏": ("我可能过敏了，需要帮助。", "双手医疗症状词补全助词。"),
        "急诊": ("请带我去急诊室！", "双手紧急医疗地点词补全祈使句。"),
        "挂号": ("请问在哪里挂号？", "双手就医流程词补全问路句。"),
        "药店": ("请问附近哪里有药店？", "双手地点词补全询问句。"),
        "报警": ("情况紧急，请帮忙报警！", "双手应急动词补全祈使句。"),
        "着火": ("不好了，着火了！请快撤离！", "双手高优先级火警警示。"),
        "地震": ("发生地震了！请注意避险！", "双手高优先级灾害警示。"),
        "电梯": ("请问电梯在哪里？", "双手公共设施词补全问路句。"),
        "楼梯": ("请走安全楼梯。", "双手公共设施词补全提示句。"),
        "在哪里": ("请问在哪里？", "疑问词补全礼貌起首与问号。"),
        "吃药": ("我需要吃药。", "医疗动作词补全主语与需求动词。"),
        "生病": ("我生病了。", "症状词补全状态助词「了」。"),
        "发烧": ("我发烧了，不太舒服。", "双手症状词补全语境。"),
        "害怕": ("我有点害怕。", "情绪词补全主语与程度副词。"),
        "问": ("我想问一个问题。", "动词补全宾语。"),
        "救命": ("救命！请快帮帮我！", "双手紧急呼救词。"),
        "停止": ("请立刻停止！", "双手警示词补全祈使句。"),
        "保护": ("请保护好大家。", "双手守护动词补全宾语。"),
        "小心": ("请注意小心！", "双手提醒词补全祈使结构。"),
        "出口": ("请问出口在哪里？", "公共安全地点词补全询问句。"),
        "安全": ("这里很安全，请放心。", "双手状态词补全完整句。"),
        "注意": ("请注意看这里！", "双手警示词补全祈使句。"),

        # ---- 生活高频 (72) ----
        "我": ("是我。", "第一人称代词补全判断动词。"),
        "你": ("你好，是你吗？", "第二人称代词补全语境。"),
        "他": ("是他。", "第三人称代词补全判断动词。"),
        "我们": ("我们在一起。", "复数代词补全短句。"),
        "需要": ("我需要一些帮助。", "需求动词补全主宾语。"),
        "水": ("我想喝一点水。", "名词需求补全动词「喝」。"),
        "吃饭": ("我想去吃饭。", "动作词补全意愿动词。"),
        "学习": ("我正在学习。", "动作词补全进行体。"),
        "看书": ("我正在看书。", "双手动作词补全进行体。"),
        "家": ("我想回家。", "地点词补全动词「回」。"),
        "学校": ("我要去学校。", "地点词补全主谓。"),
        "去": ("我要出发去了。", "趋向动词补全主语。"),
        "来": ("请过来这里。", "趋向动词补全祈使句。"),
        "休息": ("我想休息一下。", "动作词补全动量词。"),
        "坐下": ("请坐下休息。", "动作词补全礼貌祈使。"),
        "睡觉": ("我想去睡觉了。", "动作词补全助词。"),
        "打电话": ("我要打个电话。", "动作词补全主语与量词。"),
        "写字": ("我正在写字。", "动作词补全进行体。"),
        "钱": ("请问多少钱？", "高频消费词补全常用问句。"),
        "看": ("请看这里。", "动词补全祈使宾语。"),
        "听": ("我正在认真听。", "动词补全进行体。"),
        "说": ("请慢慢说。", "动词补全礼貌表达。"),
        "公交": ("请问公交车站在哪里？", "出行词补全常用问句。"),
        "火车": ("我要去坐火车。", "双手交通词补全动宾。"),
        "高铁": ("我要去坐高铁。", "双手交通词补全动宾。"),
        "飞机": ("我要去坐飞机。", "双手交通词补全动宾。"),
        "出租车": ("我想打一辆出租车。", "双手交通词补全动宾量词。"),
        "银行": ("请问附近有银行吗？", "双手生活地点词补全问句。"),
        "快递": ("请问我的快递到了吗？", "双手生活词补全常见询问。"),
        "外卖": ("我点了一份外卖。", "双手生活词补全主谓宾。"),
        "点菜": ("你好，我想点菜。", "双手餐饮词补全礼貌请求。"),
        "结账": ("你好，请帮忙结账。", "双手消费词补全礼貌请求。"),
        "密码": ("请问密码是多少？", "双手高频词补全询问句。"),
        "充电": ("请问这里可以充电吗？", "双手生活词补全询问句。"),
        "网络": ("请问这里有网络吗？", "双手数字生活词补全询问句。"),
        "电脑": ("我正在用电脑处理事情。", "双手物品词补全主谓结构。"),
        "钥匙": ("请问你看到我的钥匙了吗？", "双手物品词补全常见问句。"),
        "眼镜": ("我要戴上眼镜。", "双手物品词补全动词。"),
        "雨伞": ("出门记得带把雨伞。", "双手物品词补全动宾量词。"),
        "喝茶": ("请喝茶！", "双手待客词补全礼貌祈使。"),
        "咖啡": ("我想喝一杯咖啡。", "双手饮品词补全量词。"),
        "水果": ("请吃一点水果。", "双手饮食词补全礼貌邀请。"),
        "衣服": ("这件衣服很好看。", "双手日常词补全判断句。"),
        "上课": ("马上要上课了。", "双手校园词补全时间状语。"),
        "下课": ("下课了，休息一下吧。", "双手校园词补全助词。"),
        "考试": ("祝你考试顺利！", "双手校园词补全祝福语境。"),
        "作业": ("我正在写作业。", "双手校园词补全动词「写」。"),
        "毕业": ("祝贺顺利毕业！", "双手校园里程碑词补全祝贺。"),
        "面试": ("我今天有一场面试。", "双手职场词补全主谓量词。"),
        "开会": ("我现在要去开会。", "双手职场词补全主谓。"),
        "加班": ("今天晚上可能要加班。", "双手职场词补全语境。"),
        "寻找": ("我正在寻找一些东西。", "双手动作词补全进行体。"),
        "等待": ("请耐心等待一下。", "双手动作词补全礼貌表达。"),
        "开始": ("我们现在开始吧！", "双手流程词补全邀请句。"),
        "结束": ("事情已经结束了。", "双手流程词补全完成态。"),
        "忘记": ("不好意思，我忘记了。", "双手认知词补全助词「了」。"),
        "记住": ("好的，我记住了。", "双手认知词补全确认语。"),
        "合作": ("我们一起合作吧。", "双手协作动词补全复数主语。"),
        "工作": ("我正在工作。", "双手动作词补全进行体。"),
        "买东西": ("我想去买东西。", "双手购物词补全主语。"),
        "走路": ("我准备走路过去。", "双手移动词补全完整句。"),
        "拍照": ("我们一起拍张照吧！", "双手生活词补全邀请句。"),
        "房间": ("这是我的房间。", "双手地点词补全判断句。"),
        "厕所": ("请问洗手间在哪里？", "双手公共地点词补全礼貌问路。"),
        "餐厅": ("我们去餐厅吃饭吧。", "双手地点词补全邀请句。"),
        "车站": ("请问车站怎么走？", "双手交通词补全问路句。"),
        "地铁": ("我要去坐地铁。", "双手交通词补全主谓。"),
        "超市": ("我要去超市买东西。", "双手地点词补全连动句。"),
        "公司": ("我要去公司上班。", "双手职场地点词补全语境。"),
        "开门": ("请帮忙开一下门。", "双手动作词补全礼貌祈使。"),
        "关门": ("请顺手关一下门。", "双手动作词补全礼貌祈使。"),
        "手机": ("我的手机在这里。", "双手物品词补全完整句。"),

        # ---- 情感社交 (30) ----
        "开心": ("我非常开心！", "情绪形容词补全主语与程度副词。"),
        "高兴": ("见到你真高兴！", "双手喜悦情绪词。"),
        "爱": ("我爱你！", "情感动词补全主宾语。"),
        "喜欢": ("我很喜欢！", "双手情感词补全主语。"),
        "老师": ("老师您好！", "称呼词补全礼貌问候。"),
        "爸爸": ("爸爸，辛苦了！", "双手家庭称呼词。"),
        "妈妈": ("妈妈，我爱你！", "双手家庭称呼词。"),
        "同学": ("同学你好！", "双手校园称呼词。"),
        "对": ("对的，没问题。", "确认词补全自然回应。"),
        "错": ("这样不太对，错了。", "否定词补全缓和表达。"),
        "不好": ("不太好，请再想想。", "否定形容词补全表达。"),
        "不同意": ("我不同意这个方案。", "双手反对表达补全主宾语。"),
        "生气": ("我有点生气了。", "情绪词补全主语与程度副词。"),
        "知道": ("我知道了。", "认知词补全主语与助词「了」。"),
        "加油": ("加油，你可以的！", "双手鼓励词。"),
        "坚持": ("只要坚持，一定能成功！", "双手励志词补全完整句。"),
        "成功": ("太棒了，成功了！", "双手喜悦结果词。"),
        "鼓掌": ("太棒了，为你鼓掌！", "双手赞美动作。"),
        "一起": ("我们一起吧！", "双手共同词补全邀请句。"),
        "恭喜": ("恭喜你！", "双手祝贺词补全宾语。"),
        "祝福": ("送上最美好的祝福！", "双手祝愿词。"),
        "担心": ("我有点担心。", "双手情绪词补全主语与程度副词。"),
        "紧张": ("别紧张，放轻松。", "双手情绪词补全安抚语境。"),
        "感动": ("我非常感动！", "双手情感词补全主语与副词。"),
        "骄傲": ("我为你感到骄傲！", "双手情感词补全称赞句。"),
        "难过": ("我有点难过。", "双手情绪词补全主语。"),
        "舒服": ("感觉非常舒服。", "双手感受词补全程度副词。"),
        "漂亮": ("真漂亮！", "双手赞美词补全程度副词。"),
        "重要": ("这件事非常重要。", "双手评价词补全主语与副词。"),
        "聪明": ("你真聪明！", "双手赞美词补全主语与副词。"),

        # ---- 时间形容与常用语法词 (25) ----
        "今天": ("今天。", "时间词直译。"),
        "明天": ("明天见。", "时间词补全常用表达。"),
        "昨天": ("昨天发生的事。", "双手时间词补全语境。"),
        "现在": ("就是现在。", "双手时间词补全强调句。"),
        "时间": ("请问现在几点了？", "双手时间词补全高频问句。"),
        "快": ("请快一点！", "副词补全祈使句。"),
        "慢": ("别着急，慢慢来。", "副词补全安抚短句。"),
        "冷": ("今天天气好冷。", "天气形容词补全完整句。"),
        "热": ("今天天气好热。", "双手天气词补全完整句。"),
        "晴天": ("今天是大晴天，天气真好！", "双手天气词补全自然表达。"),
        "下雨": ("外面下雨了，记得带伞。", "天气词补全贴心提醒。"),
        "下雪": ("外面下雪了，注意保暖！", "双手天气词补全贴心提醒。"),
        "太阳": ("今天出太阳了，天气真好！", "双手天气词补全自然表达。"),
        "饿": ("我肚子饿了，想吃饭。", "状态词补全主语与助词。"),
        "渴": ("我口渴了，想喝水。", "状态词补全主语与需求。"),
        "累": ("我今天有点累了。", "状态词补全主语与程度副词。"),
        "大": ("这个很大。", "双手形容词补全主语与副词。"),
        "小": ("这个很小。", "双手形容词补全主语与副词。"),
        "很多": ("数量非常多。", "双手数量词补全完整句。"),
        "下面": ("就在下面。", "方位词补全判断表达。"),
        "便宜": ("这个价格很便宜。", "双手消费形容词补全完整句。"),
        "贵": ("这个有点贵。", "双手消费形容词补全完整句。"),
        "可以": ("好的，可以！", "双手许可情态词补全肯定回应。"),
        "不能": ("抱歉，这样不能。", "双手否定情态词补全缓和表达。"),
        "没有": ("没有。", "双手否定词直译。"),
    }

    @staticmethod
    def _merge_fingerspelling(tokens: list[str], notes: list[str]) -> list[str]:
        """Merge consecutive single A-Z fingerspelling letters into compact spelled words."""
        merged: list[str] = []
        buf: list[str] = []

        def _flush() -> None:
            if buf:
                word = "".join(buf)
                merged.append(word)
                if len(buf) >= 2:
                    notes.append(f"合并连续汉语指拼字母「{word}」")
                buf.clear()

        for tok in tokens:
            if _FS_LETTER_RE.match(tok):
                buf.append(tok)
            else:
                _flush()
                merged.append(tok)
        _flush()
        return merged

    def translate(self, glosses: list[str]) -> dict[str, Any]:
        """Translate a list of CSL gloss tokens (and/or fingerspelling letters) into natural Chinese."""
        cleaned = [g.strip() for g in glosses if g and g.strip()]
        if not cleaned:
            return {
                "glosses": [],
                "translation": "",
                "grammar_notes": "当前 Gloss 序列为空，请先输入或识别手语手势。",
                "confidence": 0.0,
                "mode": "rule_semantic",
            }

        # Preserve repeated fingerspelling letters (e.g. "B", "O", "O", "K"), dedupe consecutive word glosses
        deduped: list[str] = []
        for tok in cleaned:
            if _FS_LETTER_RE.match(tok):
                deduped.append(tok)
            elif not deduped or deduped[-1] != tok:
                deduped.append(tok)

        # Pure fingerspelling sequence
        if all(_FS_LETTER_RE.match(t) for t in deduped):
            spelled = "".join(deduped)
            return {
                "glosses": deduped,
                "translation": f"指拼拼写：{spelled}",
                "grammar_notes": f"识别为汉语手指字母指拼序列（共 {len(deduped)} 字母），自动拼合输出。",
                "confidence": 0.96,
                "mode": "fingerspell",
            }

        key = tuple(deduped)
        if key in self.EXACT_PATTERNS:
            sentence, note = self.EXACT_PATTERNS[key]
            return {
                "glosses": deduped,
                "translation": sentence,
                "grammar_notes": note,
                "confidence": 0.96,
                "mode": "rule_semantic",
            }

        if len(deduped) == 1:
            g = deduped[0]
            if g in self.SINGLE_MAP:
                sent, note = self.SINGLE_MAP[g]
            elif g in NUMBERS:
                sent, note = f"数字「{g}」。", "数字手势直译为汉语数词表达。"
            else:
                sent, note = f"{g}。", "孤立词/自定义手势直译并补全汉语标点。"
            return {
                "glosses": deduped,
                "translation": sent,
                "grammar_notes": note,
                "confidence": 0.93,
                "mode": "rule_semantic",
            }

        # Pure number sequence
        if all(t in NUMBERS for t in deduped):
            num_str = "".join(deduped)
            return {
                "glosses": deduped,
                "translation": f"数字：{num_str}。",
                "grammar_notes": "识别为连续数字手势序列（支持 0~10 及百/千/万），按原序组合输出。",
                "confidence": 0.95,
                "mode": "numeric_seq",
            }

        # General multi-gloss POS-driven CSL compositional grammar engine
        notes: list[str] = []
        tokens = self._merge_fingerspelling(deduped, notes)
        clauses: list[str] = []

        # 1. Relocate misplaced "请问" to sentence beginning
        if "请问" in tokens and tokens[0] != "请问" and len(tokens) >= 2:
            tokens.remove("请问")
            tokens.insert(0, "请问")
            notes.append("将后置的礼貌词「请问」前移至句首以符合汉语习惯")

        # 2. Extract leading greetings / polite markers
        leading: list[str] = []
        while tokens and tokens[0] in LEADING_POLITE and len(tokens) > 1:
            leading.append(tokens.pop(0))
        if leading:
            clauses.append("，".join(leading))
            notes.append(f"提取句首礼貌/问候语「{'、'.join(leading)}」独立分句")

        # 3. Extract trailing courtesy / closing expressions
        trailing: list[str] = []
        while tokens and tokens[-1] in TRAILING_POLITE and len(tokens) > 1:
            trailing.insert(0, tokens.pop())

        # 4. Extract emergency prefix ("救命"/"着火"/"地震")
        if tokens and tokens[0] in {"救命", "着火", "地震"} and len(tokens) > 1:
            em = tokens.pop(0)
            clauses.append(f"{em}了" if em in {"着火", "地震"} else em)
            notes.append(f"前置高优先级紧急词「{em}」强化警示")

        # 5. Question handling ("在哪里" or "请问 + 可以 ...")
        is_where_q = "在哪里" in tokens
        is_yesno_q = ("请问" in leading and any(t in {"可以", "有", "没有"} for t in tokens))
        is_question = is_where_q or is_yesno_q

        if is_where_q:
            non_q = [t for t in tokens if t != "在哪里"]
            if non_q:
                reordered = self._reorder_csl_clause(non_q, notes)
                topic = self._render_phrase(reordered, notes)
                clauses.append(f"{topic}在哪里")
                notes.append("将疑问词「在哪里」置于话题后构成汉语特指疑问句")
            else:
                clauses.append("在哪里")
        elif tokens:
            reordered = self._reorder_csl_clause(tokens, notes)
            phrase = self._render_phrase(reordered, notes)
            if is_yesno_q and not phrase.endswith("吗"):
                phrase += "吗"
                notes.append("礼貌询问句尾补全疑问助词「吗」")
            clauses.append(phrase)

        if trailing:
            clauses.append("，".join(trailing))
            notes.append(f"保留句尾社交结束语「{'、'.join(trailing)}」")

        body = "，".join([c for c in clauses if c])
        if is_question:
            sentence = body + "？"
        elif any(
            t in {
                "救命", "危险", "着火", "地震", "报警", "开心", "高兴", "再见", "晚安",
                "谢谢", "感谢", "加油", "欢迎", "成功", "鼓掌", "爱", "停止", "恭喜",
                "祝福", "小心", "注意", "毕业", "感动", "骄傲",
            }
            for t in deduped
        ):
            sentence = body + "！"
        else:
            sentence = body + "。"

        if not notes:
            notes.append("按自然汉语主谓宾语序拼接词流并补全标点。")

        return {
            "glosses": deduped,
            "translation": sentence,
            "grammar_notes": "；".join(notes) + "。",
            "confidence": 0.91,
            "mode": "csl_grammar",
        }

    def _reorder_csl_clause(self, tokens: list[str], notes: list[str]) -> list[str]:
        """Reorder common CSL topic-comment (OSV) & verb-final (SOV) clauses into natural Chinese SVO."""
        if len(tokens) < 2:
            return tokens

        arr = list(tokens)

        # [Object, Subject, Modal/Verb] -> [Subject, Modal/Verb, Object]
        if (
            len(arr) == 3
            and arr[0] in OBJECTS
            and arr[1] in PRONOUNS
            and (arr[2] in MODALS or arr[2] in ACTION_VERBS)
        ):
            notes.append(f"将手语话题前置语序「{arr[0]} {arr[1]} {arr[2]}」重排为汉语主谓宾语序")
            return [arr[1], arr[2], arr[0]]

        # [Time, Object, Subject, Modal/Verb] -> [Time, Subject, Modal/Verb, Object]
        if (
            len(arr) == 4
            and arr[0] in TIME_WORDS
            and arr[1] in OBJECTS
            and arr[2] in PRONOUNS
            and (arr[3] in MODALS or arr[3] in ACTION_VERBS)
        ):
            notes.append("将手语「时间 + 话题 + 主语 + 动词」重排为自然汉语主谓宾语序")
            return [arr[0], arr[2], arr[3], arr[1]]

        # [Subject, Object/Pronoun/Action, Modal/CoreVerb] (SOV) -> [Subject, Modal/CoreVerb, Object]
        if (
            len(arr) == 3
            and arr[0] in PRONOUNS
            and (arr[1] in OBJECTS or arr[1] in PRONOUNS or arr[1] in ACTION_VERBS)
            and (arr[2] in MODALS or arr[2] in {"去", "来", "帮助", "保护", "寻找", "忘记", "记住"})
        ):
            notes.append(f"将手语动词后置语序「{arr[0]} {arr[1]} {arr[2]}」调整为汉语动宾语序")
            return [arr[0], arr[2], arr[1]]

        # [..., Place/Transit, "去"] -> [..., "去", Place/Transit]
        if len(arr) >= 3 and arr[-1] == "去" and arr[-2] in (PLACES | TRANSIT):
            notes.append("将后置趋向动词「去」前移至目的地/交通词前")
            return arr[:-2] + ["去", arr[-2]]

        # ["朋友"/"同学", "我", ...] -> ["我", "和", "朋友"/"同学", ...]
        if len(arr) >= 3 and arr[0] in {"朋友", "同学"} and arr[1] == "我":
            notes.append(f"将「{arr[0]} 我」调整为更自然的「我和{arr[0]}」")
            return ["我", "和", arr[0]] + arr[2:]

        return arr

    def _render_phrase(self, tokens: list[str], notes: list[str]) -> str:
        """Render a core clause with Chinese function words, prepositions, measure words, and aspect markers."""
        out: list[str] = []
        i = 0
        while i < len(tokens):
            t = tokens[i]
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None

            # "需要" + place -> "需要去[place]"
            if t == "需要" and nxt in PLACES:
                out.append(f"需要去{nxt}")
                notes.append(f"在「需要 + {nxt}」间补全趋向动词「去」")
                i += 2
                continue
            # "需要" + "水" -> "需要喝水"
            if t == "需要" and nxt in {"水", "咖啡"}:
                out.append(f"需要喝{nxt}")
                notes.append(f"在「需要 + {nxt}」间补全动词「喝」")
                i += 2
                continue
            # "需要" + carry item ("雨伞"/"钥匙") -> "需要带..."
            if t == "需要" and nxt in {"雨伞", "钥匙"}:
                out.append(f"需要带{nxt}")
                notes.append(f"在「需要 + {nxt}」间补全动词「带」")
                i += 2
                continue
            # "需要" + person ("警察"/"医生"/"老师") -> "需要找..."
            if t == "需要" and nxt in {"警察", "医生", "老师"}:
                out.append(f"需要找{nxt}")
                notes.append(f"在「需要 + {nxt}」间补全动词「找」")
                i += 2
                continue
            # "一起" + place/action -> "一起去..."
            if t == "一起" and nxt in (PLACES | {"买东西", "吃饭", "看书", "拍照", "喝茶"}):
                out.append(f"一起去{nxt}")
                notes.append(f"在「一起 + {nxt}」间补全趋向动词「去」")
                i += 2
                continue
            # Transit completion: [Pronoun/Time/去] + 高铁/火车/飞机/地铁/公交 -> 坐...
            if t in TRANSIT and out and out[-1] not in {"坐", "乘", "打"} and nxt != "在哪里":
                verb = "打" if t == "出租车" else "坐"
                out.append(f"{verb}{t}")
                notes.append(f"在交通词「{t}」前补全动词「{verb}」")
                i += 1
                continue
            # Number + noun -> insert Chinese classifier
            if t in NUMBERS and nxt in {"水", "咖啡"}:
                num_w = "两" if t == "二" else t
                out.append(f"{num_w}杯{nxt}")
                notes.append(f"在数词「{t}」与「{nxt}」间补全量词「杯」")
                i += 2
                continue
            if t in NUMBERS and nxt in {"医院", "家", "超市", "餐厅", "公司", "学校", "药店", "银行"}:
                num_w = "两" if t == "二" else t
                out.append(f"{num_w}家{nxt}")
                notes.append(f"在数词「{t}」与「{nxt}」间补全量词「家」")
                i += 2
                continue
            if t in NUMBERS and nxt in {"朋友", "同学", "老师", "医生"}:
                num_w = "两" if t == "二" else t
                out.append(f"{num_w}位{nxt}")
                notes.append(f"在数词「{t}」与「{nxt}」间补全量词「位」")
                i += 2
                continue
            if t in NUMBERS and nxt in {"手机", "电脑"}:
                num_w = "两" if t == "二" else t
                unit = "台" if nxt == "电脑" else "部"
                out.append(f"{num_w}{unit}{nxt}")
                notes.append(f"在数词「{t}」与「{nxt}」间补全量词「{unit}」")
                i += 2
                continue
            if t in NUMBERS and nxt == "房间":
                num_w = "两" if t == "二" else t
                out.append(f"{num_w}间房间")
                notes.append(f"在数词「{t}」与「房间」间补全量词「间」")
                i += 2
                continue
            if t in NUMBERS and nxt == "看书":
                num_w = "两" if t == "二" else t
                out.append(f"看{num_w}本书")
                notes.append(f"将「{t} 看书」补全为动宾数量结构「看{num_w}本书」")
                i += 2
                continue
            if t in NUMBERS and nxt == "钱":
                out.append(f"{t}块钱")
                notes.append(f"在数词「{t}」与「钱」间补全量词「块」")
                i += 2
                continue
            # [Pronoun/Time] + Place + Action -> insert "在" (e.g. "我 学校 学习" / "今天 公司 开会")
            if t in PLACES and out and (out[-1] in PRONOUNS or out[-1] in TIME_WORDS) and nxt in ACTION_VERBS:
                out.append(f"在{t}")
                notes.append(f"在地点状语「{t}」前补全介词「在」")
                i += 1
                continue
            # Pronoun + "朋友"/"同学" + more -> "我和..."
            if t == "我" and nxt in {"朋友", "同学"} and i + 2 < len(tokens):
                out.append(f"我和{nxt}")
                notes.append(f"在并列主语「我 {nxt}」间补全连词「和」")
                i += 2
                continue
            # Symptoms / physical states
            if t == "疼痛" and out and out[-1] in PRONOUNS:
                out.append("身体很疼痛")
                notes.append("将「代词 + 疼痛」补全为「身体很疼痛」")
                i += 1
                continue
            if t in {"生病", "发烧", "过敏", "饿", "渴", "累", "下雪", "下雨"} and out:
                out.append(f"{t}了")
                notes.append(f"为状态/天气词「{t}」补全助词「了」")
                i += 1
                continue
            # Place "家" after pronoun -> "回家"
            if t == "家" and out and out[-1] in PRONOUNS:
                out.append("回家")
                notes.append("在地点词「家」前补全动词「回」")
                i += 1
                continue
            # Degree adjectives completion (skip if preceded by negation)
            if t in DEGREE_ADJS and out and out[-1] not in (NEGATIONS | {"很", "非常"}):
                out.append(f"很{t}")
                notes.append(f"在形容词「{t}」前补全程度副词「很」")
                i += 1
                continue
            if t in {"成功", "明白", "知道", "结束", "忘记", "记住", "毕业"} and out and out[-1] not in NEGATIONS:
                out.append(f"{t}了")
                notes.append(f"在「{t}」后补全完成态助词「了」")
                i += 1
                continue

            out.append(t)
            i += 1

        return "".join(out)
