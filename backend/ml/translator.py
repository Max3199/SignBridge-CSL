"""
手语翻译（SLT）模块：中国手语 120 词 Gloss 序列 -> 流畅自然汉语。

支持：
1. 全 120 词（60 单手 + 60 双手）完整孤立词自然语句映射；
2. 高频连续手语句式模板（覆盖就医、地铁问路、校园、家庭、购物、天气、职场、社交）；
3. CSL 话题-评论（OSV）与动词后置（SOV）自动语序重排；
4. 全套 0~10 及百/千/万数词量词补全、地点介词「在/去」、状态助词「了」与程度副词补全。
"""

from __future__ import annotations

from typing import Any

LEADING_POLITE = {"你好", "早安", "早上好", "请问", "对不起", "没关系", "拜托", "欢迎", "感谢", "等一下"}
TRAILING_POLITE = {"再见", "晚安", "谢谢", "不客气", "加油", "明白", "请坐", "恭喜", "祝福"}
TIME_WORDS = {"今天", "明天", "现在"}
PRONOUNS = {"我", "你", "他", "我们", "朋友", "爸爸", "妈妈", "老师", "同学", "医生"}
NUMBERS = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千", "万"}
PLACES = {"医院", "家", "学校", "厕所", "餐厅", "车站", "地铁", "超市", "公司", "房间", "出口"}
OBJECTS = PLACES | {"水", "警察", "医生", "老师", "朋友", "手机", "钱", "公交", "时间", "太阳"}
MODALS = {"需要", "喜欢", "爱"}
ACTION_VERBS = {
    "吃饭", "学习", "帮助", "看书", "工作", "休息", "睡觉", "走路", "买东西", "吃药",
    "保护", "合作", "鼓掌", "去", "来", "停止", "坐下", "打电话", "写字", "看", "听",
    "说", "问", "拍照", "开门", "关门", "坚持",
}
SYMPTOMS = {"疼痛", "生病", "发烧", "饿", "渴", "累", "害怕", "生气"}
WEATHER = {"下雨", "冷", "太阳"}


class SignLanguageTranslator:
    """Compositional 120-sign CSL Gloss -> Natural Chinese translator with grammar notes."""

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
        ("今天", "下雨", "冷", "小心"): (
            "今天下雨很冷，请注意小心！",
            "补全程度副词「很」与提醒动词「注意」，使天气关怀表达更自然。",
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
        # 日常问候
        "你好": ("你好！", "单手语问候词，补全感叹标点。"),
        "早安": ("早安，祝你今天愉快！", "早间问候词补全温馨祝福。"),
        "早上好": ("早上好！", "双手晨间问候词。"),
        "晚安": ("晚安，好梦！", "双手晚间道别词。"),
        "谢谢": ("谢谢你！", "致谢词补全宾语「你」。"),
        "感谢": ("非常感谢你的帮助！", "双手正式致谢表达。"),
        "再见": ("再见！", "道别词。"),
        "对不起": ("对不起。", "致歉表达。"),
        "没关系": ("没关系。", "宽慰回应表达。"),
        "不客气": ("不客气！", "礼貌回应表达。"),
        "请问": ("请问一下。", "礼貌起首语补全语气词。"),
        "欢迎": ("热烈欢迎你！", "双手迎客问候。"),
        "朋友": ("你好，我的朋友！", "双手称呼词补全社交语境。"),
        "明白": ("我明白了。", "认知回应词补全主语与助词「了」。"),
        "拜托": ("拜托你了！", "双手恳请词补全宾语。"),
        "等一下": ("请稍等一下。", "双手礼貌示意词补全敬语。"),
        "请坐": ("请坐！", "双手礼貌让座表达。"),
        "不知道": ("我不太清楚，不知道。", "双手不确定表达补全主语。"),
        # 紧急求助
        "帮助": ("请帮帮我！", "求助词补全祈使句。"),
        "医院": ("我要去医院。", "医疗地点词补全主谓结构。"),
        "医生": ("请问医生在哪里？我需要看医生。", "双手医疗人员词补全就医语境。"),
        "警察": ("请帮忙找警察！", "紧急求助词补全语境。"),
        "危险": ("小心，有危险！", "警示词补全提醒短句。"),
        "疼痛": ("我觉得身体很疼痛。", "症状词补全主语与程度副词。"),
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
        # 生活高频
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
        # 情感社交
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
        # 时间形容
        "今天": ("今天。", "时间词直译。"),
        "明天": ("明天见。", "时间词补全常用表达。"),
        "现在": ("就是现在。", "双手时间词补全强调句。"),
        "时间": ("请问现在几点了？", "双手时间词补全高频问句。"),
        "快": ("请快一点！", "副词补全祈使句。"),
        "慢": ("别着急，慢慢来。", "副词补全安抚短句。"),
        "冷": ("今天天气好冷。", "天气形容词补全完整句。"),
        "下雨": ("外面下雨了，记得带伞。", "天气词补全贴心提醒。"),
        "太阳": ("今天出太阳了，天气真好！", "双手天气词补全自然表达。"),
        "饿": ("我肚子饿了，想吃饭。", "状态词补全主语与助词。"),
        "渴": ("我口渴了，想喝水。", "状态词补全主语与需求。"),
        "累": ("我今天有点累了。", "状态词补全主语与程度副词。"),
        "大": ("这个很大。", "双手形容词补全主语与副词。"),
        "小": ("这个很小。", "双手形容词补全主语与副词。"),
        "很多": ("数量非常多。", "双手数量词补全完整句。"),
        "下面": ("就在下面。", "方位词补全判断表达。"),
    }

    def translate(self, glosses: list[str]) -> dict[str, Any]:
        """Translate a list of CSL gloss tokens into natural Chinese with grammar notes."""
        cleaned = [g.strip() for g in glosses if g and g.strip()]
        if not cleaned:
            return {
                "glosses": [],
                "translation": "",
                "grammar_notes": "当前 Gloss 序列为空，请先输入或识别手语手势。",
                "confidence": 0.0,
                "mode": "rule_semantic",
            }

        deduped: list[str] = []
        for tok in cleaned:
            if not deduped or deduped[-1] != tok:
                deduped.append(tok)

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
                sent, note = f"{g}。", "孤立词直译并补全汉语标点。"
            return {
                "glosses": deduped,
                "translation": sent,
                "grammar_notes": note,
                "confidence": 0.93,
                "mode": "rule_semantic",
            }

        # Pure number sequence (e.g. ["一", "百", "二", "十"] or ["一", "三", "五", "八"])
        if all(t in NUMBERS for t in deduped):
            num_str = "".join(deduped)
            return {
                "glosses": deduped,
                "translation": f"数字：{num_str}。",
                "grammar_notes": "识别为连续数字手势序列（支持 0~10 及百/千/万），按原序组合输出。",
                "confidence": 0.95,
                "mode": "numeric_seq",
            }

        # General multi-gloss CSL compositional grammar engine
        tokens = list(deduped)
        notes: list[str] = []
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

        # 4. Extract emergency prefix ("救命")
        if tokens and tokens[0] == "救命" and len(tokens) > 1:
            tokens.pop(0)
            clauses.append("救命")
            notes.append("前置紧急呼救词「救命」强化警示")

        # 5. Question handling ("在哪里")
        is_question = "在哪里" in tokens
        if is_question:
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
            clauses.append(self._render_phrase(reordered, notes))

        if trailing:
            clauses.append("，".join(trailing))
            notes.append(f"保留句尾社交结束语「{'、'.join(trailing)}」")

        body = "，".join([c for c in clauses if c])
        if is_question:
            sentence = body + "？"
        elif any(
            t in {
                "救命", "危险", "开心", "高兴", "再见", "晚安", "谢谢", "感谢",
                "加油", "欢迎", "成功", "鼓掌", "爱", "停止", "恭喜", "祝福", "小心", "注意",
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
            and (arr[2] in MODALS or arr[2] in {"去", "来", "帮助", "保护"})
        ):
            notes.append(f"将手语动词后置语序「{arr[0]} {arr[1]} {arr[2]}」调整为汉语动宾语序")
            return [arr[0], arr[2], arr[1]]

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
            if t == "需要" and nxt == "水":
                out.append("需要喝水")
                notes.append("在「需要 + 水」间补全动词「喝」")
                i += 2
                continue
            # "需要" + person ("警察"/"医生"/"老师") -> "需要找..."
            if t == "需要" and nxt in {"警察", "医生", "老师"}:
                out.append(f"需要找{nxt}")
                notes.append(f"在「需要 + {nxt}」间补全动词「找」")
                i += 2
                continue
            # "一起" + place/action -> "一起去..."
            if t == "一起" and nxt in (PLACES | {"买东西", "吃饭", "看书", "拍照"}):
                out.append(f"一起去{nxt}")
                notes.append(f"在「一起 + {nxt}」间补全趋向动词「去」")
                i += 2
                continue
            # Number + noun -> insert Chinese classifier
            if t in NUMBERS and nxt == "水":
                out.append(f"{t}杯水")
                notes.append(f"在数词「{t}」与「水」间补全量词「杯」")
                i += 2
                continue
            if t in NUMBERS and nxt in {"医院", "家", "超市", "餐厅", "公司", "学校"}:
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
            if t in NUMBERS and nxt == "手机":
                num_w = "两" if t == "二" else t
                out.append(f"{num_w}部手机")
                notes.append(f"在数词「{t}」与「手机」间补全量词「部」")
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
            # Pronoun + Place + Action -> insert "在" (e.g. "我 学校 学习" -> "我在学校学习")
            if t in PLACES and out and out[-1] in PRONOUNS and nxt in ACTION_VERBS:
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
            if t in {"生病", "发烧", "饿", "渴", "累"} and out:
                out.append(f"{t}了")
                notes.append(f"为状态词「{t}」补全助词「了」")
                i += 1
                continue
            # Place "家" after pronoun -> "回家"
            if t == "家" and out and out[-1] in PRONOUNS:
                out.append("回家")
                notes.append("在地点词「家」前补全动词「回」")
                i += 1
                continue
            # Degree adjectives completion
            if t in {"开心", "高兴", "大", "小", "快", "慢", "冷"} and out and out[-1] != "很":
                out.append(f"很{t}")
                notes.append(f"在形容词「{t}」前补全程度副词「很」")
                i += 1
                continue
            if t in {"成功", "明白", "知道"} and out:
                out.append(f"{t}了")
                notes.append(f"在「{t}」后补全完成态助词「了」")
                i += 1
                continue

            out.append(t)
            i += 1

        return "".join(out)
