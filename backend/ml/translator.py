"""
手语翻译（SLT）模块：中国手语 60 词 Gloss 序列 -> 流畅自然汉语。

针对中国手语（CSL）与汉语的语序及语法差异进行深度建模：
1. 礼貌起首与结束语自动抽取与归位（例如句尾的「请问」自动前置，「谢谢/不客气」独立分句）。
2. 话题-评论（OSV）与动词后置语序重排（例如「水 我 需要」->「我需要喝水」，「医院 我 去」->「我要去医院」）。
3. 高频功能词、动宾搭配、趋向动词、程度副词与数词量词自动补全（支持 0~10 全套数字）。
4. 全 60 词完整孤立词自然语句映射与丰富多轮场景句式模板。
"""

from __future__ import annotations

from typing import Any

LEADING_POLITE = {"你好", "请问", "对不起", "没关系", "拜托", "欢迎"}
TRAILING_POLITE = {"再见", "谢谢", "不客气", "加油", "明白"}
TIME_WORDS = {"今天", "明天"}
PRONOUNS = {"我", "你", "他", "我们", "朋友"}
NUMBERS = {"零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"}
PLACES = {"医院", "家"}
OBJECTS = {"水", "医院", "家", "警察", "朋友"}
MODALS = {"需要", "喜欢", "爱"}
ACTION_VERBS = {
    "吃饭", "学习", "帮助", "看书", "工作", "休息", "睡觉",
    "走路", "买东西", "吃药", "保护", "合作", "鼓掌", "去", "来", "停止",
}
SYMPTOMS = {"疼痛", "生病", "发烧"}
ADJECTIVES = {"开心", "不好", "大", "小", "很多", "快", "成功", "危险"}
EMERGENCY_WORDS = {"救命", "危险", "警察", "疼痛", "发烧", "生病", "停止", "保护"}


class SignLanguageTranslator:
    """Compositional CSL Gloss -> Natural Chinese translator with topic-comment reordering and grammar notes."""

    EXACT_PATTERNS: dict[tuple[str, ...], tuple[str, str]] = {
        ("你好", "请问", "医院", "在哪里"): (
            "你好，请问医院在哪里？",
            "识别为「礼貌问候 + 地点询问」结构，在问候语后分句，保留特指疑问语序并补全问号。",
        ),
        ("我", "需要", "帮助"): (
            "您好，我需要帮助。",
            "识别为「主语 + 需求动词 + 宾语」求助句式，补充礼貌前缀与句末标点。",
        ),
        ("我", "疼痛", "需要", "医院"): (
            "我身体疼痛，需要去医院。",
            "手语常省略趋向动词：将「我 疼痛」补全为「我身体疼痛」，并在「医院」前补充动词「去」。",
        ),
        ("今天", "我", "发烧", "需要", "吃药"): (
            "今天我发烧了，需要吃药。",
            "识别为「时间状语 + 症状 + 医疗需求」句式，为「发烧」补全状态助词「了」并划分意群。",
        ),
        ("我", "学习", "开心"): (
            "我学习很开心！",
            "手语「话题-评论」结构转汉语时补充程度副词「很」，增强自然度。",
        ),
        ("谢谢", "你", "再见"): (
            "谢谢你，再见！",
            "识别为连续社交礼貌短句，自动划分「致谢」与「道别」意群。",
        ),
        ("谢谢", "你", "不客气", "再见"): (
            "谢谢你。——不客气，再见！",
            "识别为礼貌对话应答序列，按话轮添加分隔标点。",
        ),
        ("你好", "朋友", "欢迎"): (
            "你好，朋友，欢迎你！",
            "识别为单双手混合社交问候句，拆分称呼语「朋友」并补全宾语「你」。",
        ),
        ("我", "看书", "学习", "加油"): (
            "我正在看书学习，加油！",
            "补全进行体副词「正在」，在鼓励语「加油」前分句。",
        ),
        ("我们", "一起", "合作", "成功"): (
            "我们一起合作成功了！",
            "识别为双手协作叙事句，补全完成态助词「了」与感叹标点。",
        ),
        ("我", "明白", "合作", "成功"): (
            "我明白了，我们合作成功！",
            "为「明白」补全完成态「了」，后半句补全复数主语「我们」。",
        ),
        ("明天", "我们", "一起", "买东西"): (
            "明天我们一起去买东西。",
            "在「一起 + 买东西」间补全趋向动词「去」，构成自然口语表达。",
        ),
        ("我", "需要", "水"): (
            "我需要喝水。",
            "在「需要 + 水」间补全高频动词「喝」。",
        ),
        ("我", "需要", "警察"): (
            "紧急情况，我需要找警察求助！",
            "检测到紧急关键词「警察」，补全动词「找」并强化求助语气。",
        ),
        ("危险", "帮助"): (
            "这里有危险，请立刻帮助我！",
            "检测到双重紧急信号「危险 + 帮助」，补全紧急祈使结构。",
        ),
        ("救命", "警察"): (
            "救命！请帮忙报警找警察！",
            "检测到高优先级紧急词「救命 + 警察」，生成清晰紧急呼救语句。",
        ),
        ("对不起", "没关系"): (
            "对不起。——没关系。",
            "识别为道歉与回应对话组合，按话轮分隔标点。",
        ),
        ("我", "爱", "你"): (
            "我爱你！",
            "识别标准主谓宾情感句，补全感叹标点。",
        ),
        ("我", "喜欢", "你"): (
            "我喜欢你！",
            "识别标准主谓宾情感句，补全感叹标点。",
        ),
        ("朋友", "加油"): (
            "朋友，加油！",
            "识别为称呼 + 鼓励祈使短句。",
        ),
        ("合作", "成功"): (
            "我们合作成功了！",
            "补全复数主语「我们」与完成态助词「了」。",
        ),
    }

    SINGLE_MAP: dict[str, tuple[str, str]] = {
        "你好": ("你好！", "单手语问候词，补全感叹标点。"),
        "谢谢": ("谢谢你！", "单手语致谢词，补全宾语「你」。"),
        "再见": ("再见！", "单手语道别词。"),
        "对不起": ("对不起。", "单手语致歉表达。"),
        "没关系": ("没关系。", "单手语回应表达。"),
        "请问": ("请问一下。", "单手语礼貌起首语，补充语气词。"),
        "帮助": ("请帮帮我！", "紧急求助词补全祈使句式。"),
        "医院": ("我要去医院。", "医疗地点词补全主谓结构。"),
        "警察": ("请帮忙找警察！", "紧急求助词补全语境。"),
        "危险": ("小心，有危险！", "警示词补全提醒短句。"),
        "疼痛": ("我觉得身体很疼痛。", "症状词补全主语与程度副词。"),
        "在哪里": ("请问在哪里？", "疑问词补全礼貌起首与问号。"),
        "吃药": ("我需要吃药。", "医疗动作词补全主语与意愿动词。"),
        "生病": ("我生病了。", "症状词补全主语与状态助词「了」。"),
        "我": ("是我。", "单人称代词补全判断动词。"),
        "你": ("你好，请问是你吗？", "第二人称代词补全礼貌语境。"),
        "他": ("是他。", "第三人称代词补全判断动词。"),
        "需要": ("我需要一些帮助。", "需求动词补全主宾语。"),
        "水": ("我想要喝一点水。", "名词需求补全主谓短句。"),
        "吃饭": ("我想去吃饭。", "动作词补全主语与意愿助动词。"),
        "学习": ("我正在学习。", "动作词补全进行体表达。"),
        "家": ("我想回家。", "地点词补全动词「回」。"),
        "去": ("我要出发去了。", "趋向动词补全主语与助词。"),
        "来": ("请过来这里。", "趋向动词补全礼貌祈使表达。"),
        "休息": ("我想休息一下。", "动作词补全主语与动量词「一下」。"),
        "睡觉": ("我想去睡觉了。", "动作词补全趋向动词与语气词。"),
        "今天": ("今天。", "时间名词直译。"),
        "明天": ("明天见。", "时间名词补全常用社交表达。"),
        "开心": ("我非常开心！", "情绪形容词补全主语与程度副词。"),
        "爱": ("我爱你！", "情感动词补全主宾语。"),
        "不好": ("不太好，请小心。", "否定形容词补全缓和语气。"),
        "快": ("请快一点！", "副词补全祈使结构。"),
        "加油": ("加油，你可以的！", "双手鼓励词补全激励短句。"),
        "欢迎": ("热烈欢迎你！", "双手问候词补全宾语与感叹号。"),
        "朋友": ("你好，我的朋友！", "双手称呼词补全社交语境。"),
        "合作": ("我们一起合作吧。", "双手协作动词补全复数主语。"),
        "成功": ("太棒了，成功了！", "双手喜悦结果词补全完成态。"),
        "明白": ("我明白了。", "双手回应词补全主语与助词「了」。"),
        "看书": ("我正在看书。", "双手动作词补全进行体表达。"),
        "鼓掌": ("太棒了，为你鼓掌！", "双手赞美动作补全完整表达。"),
        "救命": ("救命！请快帮帮我！", "双手紧急呼救词强化警示语气。"),
        "我们": ("我们在一起。", "复数代词补全自然短句。"),
        "一起": ("我们一起吧！", "双手共同词补全邀请句式。"),
        "拜托": ("拜托你了！", "双手礼貌恳请词补全宾语与语气词。"),
        "喜欢": ("我很喜欢！", "双手情感词补全主语与程度副词。"),
        "大": ("这个很大。", "双手形容词补全主语与程度副词。"),
        "小": ("这个很小。", "双手形容词补全主语与程度副词。"),
        "不客气": ("不客气！", "双手礼貌回应词。"),
        "很多": ("数量非常多。", "双手程度词补全完整短句。"),
        "停止": ("请立刻停止！", "双手警示词补全祈使句。"),
        "保护": ("请保护好大家。", "双手守护动词补全宾语。"),
        "工作": ("我正在工作。", "双手动作词补全进行体。"),
        "买东西": ("我想去买东西。", "双手生活动作补全主语与趋向动词。"),
        "走路": ("我正在走路过去。", "双手移动动作补全完整句。"),
        "发烧": ("我发烧了，不太舒服。", "双手症状词补全状态助词与语境。"),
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

        # Collapse consecutive identical tokens (keep repeated digits only if separated by non-digits)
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

        # Single-word translation
        if len(deduped) == 1:
            g = deduped[0]
            if g in self.SINGLE_MAP:
                sent, note = self.SINGLE_MAP[g]
            elif g in NUMBERS:
                sent, note = f"数字{g}。", "数字手势直译为汉语数词表达。"
            else:
                sent, note = f"{g}。", "孤立词直译并补全汉语标点。"
            return {
                "glosses": deduped,
                "translation": sent,
                "grammar_notes": note,
                "confidence": 0.93,
                "mode": "rule_semantic",
            }

        # Pure number sequence (e.g. ["一", "二", "三", "五"])
        if all(t in NUMBERS for t in deduped):
            num_str = "".join(deduped)
            return {
                "glosses": deduped,
                "translation": f"数字序列：{num_str}。",
                "grammar_notes": "识别为连续数字手势序列，按原序组合输出。",
                "confidence": 0.95,
                "mode": "numeric_seq",
            }

        # General multi-gloss CSL compositional grammar engine
        tokens = list(deduped)
        notes: list[str] = []
        clauses: list[str] = []

        # 1. Relocate misplaced polite marker "请问" if it appears at the end of a question
        if "请问" in tokens and tokens[0] != "请问" and len(tokens) >= 2:
            tokens.remove("请问")
            tokens.insert(0, "请问")
            notes.append("将手语句中后置的礼貌词「请问」前移至句首以符合汉语习惯")

        # 2. Extract leading greetings / polite markers
        leading: list[str] = []
        while tokens and tokens[0] in LEADING_POLITE and len(tokens) > 1:
            leading.append(tokens.pop(0))
        if leading:
            clauses.append("，".join(leading))
            notes.append(f"提取句首问候/礼貌语「{'、'.join(leading)}」并独立分句")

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
            trailing_str = "，".join(trailing)
            clauses.append(trailing_str)
            notes.append(f"保留句尾社交结束语「{'、'.join(trailing)}」")

        body = "，".join([c for c in clauses if c])
        if is_question:
            sentence = body + "？"
        elif any(t in {"救命", "危险", "开心", "再见", "谢谢", "加油", "欢迎", "成功", "鼓掌", "爱", "停止"} for t in deduped):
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
        """Reorder common CSL topic-comment (OSV) & verb-final clauses into natural Chinese SVO."""
        if len(tokens) < 2:
            return tokens

        arr = list(tokens)

        # Case A: [Object/Place, Subject, Modal/Verb] -> [Subject, Modal/Verb, Object/Place]
        # Example: ["水", "我", "需要"] -> ["我", "需要", "水"]; ["医院", "我", "去"] -> ["我", "去", "医院"]
        if (
            len(arr) == 3
            and arr[0] in OBJECTS
            and arr[1] in PRONOUNS
            and (arr[2] in MODALS or arr[2] in ACTION_VERBS)
        ):
            notes.append(f"将手语话题前置语序「{arr[0]} {arr[1]} {arr[2]}」重排为汉语主谓宾语序")
            return [arr[1], arr[2], arr[0]]

        # Case B: [Time, Object/Place, Subject, Verb] -> [Time, Subject, Verb, Object/Place]
        if (
            len(arr) == 4
            and arr[0] in TIME_WORDS
            and arr[1] in OBJECTS
            and arr[2] in PRONOUNS
            and (arr[3] in MODALS or arr[3] in ACTION_VERBS)
        ):
            notes.append("将手语「时间 + 话题 + 主语 + 动词」语序重排为自然汉语主谓宾语序")
            return [arr[0], arr[2], arr[3], arr[1]]

        # Case C: [Subject, Object, Modal/Verb] (SOV) -> [Subject, Modal/Verb, Object]
        # Example: ["我", "医院", "去"] -> ["我", "去", "医院"]; ["我", "你", "喜欢"] -> ["我", "喜欢", "你"]
        if (
            len(arr) == 3
            and arr[0] in PRONOUNS
            and (arr[1] in OBJECTS or arr[1] in PRONOUNS or arr[1] in ACTION_VERBS)
            and (arr[2] in MODALS or arr[2] in {"去", "来", "帮助", "保护"})
        ):
            notes.append(f"将手语动词后置语序「{arr[0]} {arr[1]} {arr[2]}」调整为汉语动宾语序")
            return [arr[0], arr[2], arr[1]]

        # Case D: [Subject, Time, ...] -> move Time right after Subject or keep natural (both natural in Chinese)
        # Case E: ["朋友", "我", ...] -> ["我", "和", "朋友", ...]
        if len(arr) >= 3 and arr[0] == "朋友" and arr[1] == "我":
            notes.append("将「朋友 我」调整为更自然的「我和朋友」")
            return ["我", "和", "朋友"] + arr[2:]

        return arr

    def _render_phrase(self, tokens: list[str], notes: list[str]) -> str:
        """Render a core clause with Chinese function words, measure words, and aspect markers."""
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
            # "需要" + "警察" -> "需要找警察"
            if t == "需要" and nxt == "警察":
                out.append("需要找警察")
                notes.append("在「需要 + 警察」间补全动词「找」")
                i += 2
                continue
            # "一起" + outdoor/action verb -> "一起去..."
            if t == "一起" and nxt in {"买东西", "吃饭", "医院"}:
                out.append(f"一起去{nxt}")
                notes.append(f"在「一起 + {nxt}」间补全趋向动词「去」")
                i += 2
                continue
            # Number + noun -> insert appropriate Chinese classifier/measure word
            if t in NUMBERS and nxt == "水":
                out.append(f"{t}杯水")
                notes.append(f"在数词「{t}」与「水」间补全量词「杯」")
                i += 2
                continue
            if t in NUMBERS and nxt in {"医院", "家"}:
                out.append(f"{t}家{nxt}")
                notes.append(f"在数词「{t}」与「{nxt}」间补全量词「家」")
                i += 2
                continue
            if t in NUMBERS and nxt == "朋友":
                num_word = "两" if t == "二" else t
                out.append(f"{num_word}位朋友")
                notes.append(f"在数词「{t}」与「朋友」间补全量词「位」")
                i += 2
                continue
            if t in NUMBERS and nxt == "看书":
                num_word = "两" if t == "二" else t
                out.append(f"看{num_word}本书")
                notes.append(f"将「{t} 看书」补全为动宾数量结构「看{num_word}本书」")
                i += 2
                continue
            # Pronoun + "朋友" -> "我的朋友" / "我和朋友"
            if t == "我" and nxt == "朋友" and i + 2 < len(tokens):
                out.append("我和朋友")
                notes.append("在并列主语「我 朋友」间补全连词「和」")
                i += 2
                continue
            # Symptoms completion
            if t == "疼痛" and out and out[-1] in PRONOUNS:
                out.append("身体很疼痛")
                notes.append("将「代词 + 疼痛」补全为「身体很疼痛」")
                i += 1
                continue
            if t in {"生病", "发烧"} and out:
                out.append(f"{t}了")
                notes.append(f"为症状词「{t}」补全状态助词「了」")
                i += 1
                continue
            # Place "家" after pronoun -> "回家"
            if t == "家" and out and out[-1] in PRONOUNS:
                out.append("回家")
                notes.append("在地点词「家」前补全动词「回」")
                i += 1
                continue
            # Emotion / degree adjectives completion
            if t in {"开心", "大", "小", "快"} and out and out[-1] != "很":
                out.append(f"很{t}")
                notes.append(f"在形容词「{t}」前补全程度副词「很」")
                i += 1
                continue
            if t == "成功" and out:
                out.append("成功了")
                notes.append("在结果词「成功」后补全完成态助词「了」")
                i += 1
                continue
            if t == "明白" and out:
                out.append("明白了")
                notes.append("在认知动词「明白」后补全助词「了」")
                i += 1
                continue

            out.append(t)
            i += 1

        return "".join(out)
