/* toolcall_tokens_test.cpp -- every tool-call format, read as the server reads it: a vocabulary
 * that holds the model's markers the way its own does, the chat bridge, the decoder, the call
 * grammar and the reply parser.
 *
 * A model writes a call with its marker's token. A reply that only shows a call spells the marker
 * with ordinary tokens: the same characters, and no call. For each format a real call is read, a
 * shown one stays text, in the answer and in the reasoning, and does not arm the call grammar, a
 * real call after a shown one is read, and a call the request forces can only be written with the
 * token. Muse Glimmer's tags are ordinary text in a real call too; its tokens are in the header of
 * the message a call is. */
#include "rad_test.h"
#include "chatparse_test_util.h"

#include "../arch/common/rad_gemma4_chat.h"
#include "../arch/deepseek41/rad_deepseek41_chat.h"
#include "../arch/ernie55/chat.h"
#include "../arch/hyv4flash/chat.h"
#include "../arch/inkling2/rad_inkling2_chat.h"
#include "../arch/mistrallarge5/chat.h"
#include "../arch/museglimmer/rad_museglimmer_chat.h"
#include "../arch/spark25_bf16/chat.h"
#include "sample/gbnf.h"
#include "server/bridges.h"
#include "text/token_view.h"
#include "text/tokenizer.h"
#include "util/json.h"

#include <memory>
#include <string>
#include <vector>

using namespace rad;
using json = Json;

namespace {

/* gptoss.cpp, flint.cpp and hyv3.cpp keep their declarations to themselves. */
const RadChatFormat* gptoss_format() {
    static const RadChatFormat f = [] {
        RadChatFormat c{};
        c.struct_size         = (uint32_t)sizeof(RadChatFormat);
        c.name                = "plugin:gptoss";
        c.reasoning_open      = "<|channel|>analysis<|message|>";
        c.reasoning_close     = "<|end|>";
        c.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        c.name_prefix         = "to=functions.";
        c.args_form           = RAD_CHAT_ARGS_HARMONY;
        return c;
    }();
    return &f;
}
const RadChatFormat* flint_format() {
    static const char* const open[] = { "<tool_call>" };
    static const RadChatFormat f = [] {
        RadChatFormat c{};
        c.struct_size         = (uint32_t)sizeof(RadChatFormat);
        c.name                = "flint";
        c.reasoning_open      = "<think>";
        c.reasoning_close     = "</think>";
        c.reasoning_breaks    = open;
        c.n_reasoning_breaks  = 1;
        c.reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT;
        c.name_prefix         = "<tool_call>";
        c.name_suffix         = "";
        c.call_end            = "</tool_call>";
        c.arg_prefix          = "<arg_key>";
        c.arg_name_suffix     = "</arg_key>";
        c.arg_value_prefix    = "<arg_value>";
        c.arg_value_suffix    = "</arg_value>";
        c.string_value        = RAD_CHAT_VALUE_RAW;
        c.other_value         = RAD_CHAT_VALUE_JSON;
        c.value_newlines      = 1;
        c.triggers            = open;
        c.n_triggers          = 1;
        return c;
    }();
    return &f;
}
const RadChatFormat* hyv3_format() {
    static const char* const open[] = { "<tool_calls>" };
    static const RadChatFormat f = [] {
        RadChatFormat c{};
        c.struct_size         = (uint32_t)sizeof(RadChatFormat);
        c.name                = "hyv3";
        c.reasoning_open      = "<think>";
        c.reasoning_close     = "</think>";
        c.reasoning_breaks    = open;
        c.n_reasoning_breaks  = 1;
        c.reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT;
        c.section_open        = "<tool_calls>";
        c.section_close       = "</tool_calls>";
        c.name_prefix         = "<tool_call>";
        c.name_suffix         = "<tool_sep>";
        c.call_end            = "</tool_call>";
        c.arg_prefix          = "<arg_key>";
        c.arg_name_suffix     = "</arg_key>\n";
        c.arg_value_prefix    = "<arg_value>";
        c.arg_value_suffix    = "</arg_value>";
        c.string_value        = RAD_CHAT_VALUE_RAW;
        c.other_value         = RAD_CHAT_VALUE_JSON;
        c.triggers            = open;
        c.n_triggers          = 1;
        return c;
    }();
    return &f;
}

struct Family {
    std::string name;
    std::string fixture;                  /* the template the format derives from, or "" */
    const RadChatFormat* declared;        /* the plugin's declaration, or null */
    std::vector<std::string> control;     /* markers the model's vocabulary has as control tokens */
    std::vector<std::string> plain;       /* and as added tokens that are not special */
    std::string call;                     /* read({"path":"a.txt"}) as the model writes it */
    std::string open;                     /* what opens an answer message, where one has a header */
    std::string close;                    /* and what ends it */
    std::string start;                    /* what the reply writes before its answer */
    std::string two;                      /* two calls in one reply, "" for a format of one */
    std::string first;                    /* `call` as a reply's first message, where that differs:
                                           * the prompt already opened the turn */
};

/* `call` with the part from `from` up to `to` written twice. */
std::string twice(const std::string& call, const std::string& from, const std::string& to) {
    const size_t a = call.find(from), b = call.rfind(to) + to.size();
    return call.substr(0, b) + call.substr(a, b - a) + call.substr(b);
}

const char* const kXml = "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n"
                         "</function>\n</tool_call>";

const std::vector<Family>& families() {
    static const std::string D = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
    static const std::vector<std::string> kArgs = { "<think>", "</think>", "<tool_call>",
        "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>" };
    static const std::vector<std::string> kQwen = { "<think>", "</think>", "<tool_call>",
                                                    "</tool_call>" };
    static const std::string kTwoXml = std::string(kXml) + "\n" + kXml;
    static const std::string kKeyed = "<tool_call>read<arg_key>path</arg_key>"
                                      "<arg_value>a.txt</arg_value></tool_call>";
    static const std::string kLines = "<tool_call>read\n<arg_key>path</arg_key>\n"
                                      "<arg_value>a.txt</arg_value>\n</tool_call>";
    static const std::string kMini = "<function name=\"read\"><param name=\"path\">a.txt</param></function>";
    static const std::string kGemma = "<|tool_call>call:read{path:<|\"|>a.txt<|\"|>}<tool_call|>";
    static const std::string kNemo = "[TOOL_CALLS]read[ARGS]{\"path\": \"a.txt\"}";
    static const std::string kHy3 = "<tool_calls>\n<tool_call>read<tool_sep>\n<arg_key>path</arg_key>\n"
                                    "<arg_value>a.txt</arg_value>\n</tool_call>\n</tool_calls>";
    static const std::string kHy4 = "<tool_calls:opensource><tool_call:opensource>read"
                                    "<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>"
                                    "a.txt</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    static const std::string kErnie = "<ernie:tool_call><invoke name=\"read\"><parameter name=\"path\">a.txt"
                                      "</parameter></invoke></ernie:tool_call>";
    static const std::string kDs = "<" + D + " calls>\n<" + D + " invoke name=\"read\">\n<" + D +
                                   " parameter name=\"path\" string=\"true\">a.txt</" + D +
                                   " parameter>\n</" + D + " invoke>\n</" + D + " calls>";
    static const std::string kInk = "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\","
                                    "\"args\":{\"path\":\"a.txt\"}}<|end_message|>";
    static const std::string kOss = "<|channel|>commentary to=functions.read <|constrain|>json<|message|>"
                                    "{\"path\": \"a.txt\"}";
    static const std::string kMuse = "to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n"
                                     "<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n"
                                     "</atem:function_calls>";
    static const std::string kNext = "<|eom|><|start|>assistant ";
    static const std::vector<Family> f = {
        { "qwen3.8", "qwen3.8", nullptr, {}, kQwen, kXml, "", "", "", kTwoXml },
        { "qwen3.6", "qwen3.6", nullptr, {}, kQwen, kXml, "", "", "", kTwoXml },
        { "qwen4", "qwen4", nullptr, kQwen, {}, kXml, "", "", "", kTwoXml },
        { "qwen3", "qwen3", nullptr, {}, kQwen,
          "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n</tool_call>", "", "", "",
          "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n</tool_call>\n"
          "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n</tool_call>" },
        { "raon1", "raon1-mini", nullptr, kQwen, {}, kXml, "", "", "", kTwoXml },
        /* Its template always opens the reasoning block. */
        { "glm53", "glm53", nullptr, {}, kArgs, kKeyed, "", "", "</think>", kKeyed + kKeyed },
        { "ling3", "ling3", nullptr, {}, kArgs,
          kLines, "", "", "", kLines + "\n" + kLines },
        /* LFM3 writes the same call, and has its inner tags as tokens too. */
        { "lfm3", "qwen3.8", nullptr, {},
          { "<think>", "</think>", "<tool_call>", "</tool_call>", "<function=", "</function>",
            "<parameter=", "</parameter>" }, kXml, "", "", "", kTwoXml },
        { "minicpm5", "minicpm5", nullptr,
          { "<function", "</function>", "<param", "</param>", "<tool_call>", "</tool_call>" },
          { "<think>", "</think>" },
          kMini, "", "", "", kMini + kMini },
        { "gemma4", "gemma4", rad::arch::gemma4_chat_format(),
          { "<|tool_call>", "<tool_call|>", "<|\"|>", "<|channel>", "<channel|>" }, {},
          kGemma, "", "", "", kGemma + kGemma },
        { "mistrallarge5", "../../../deploy/chat-templates/mistrallarge5.jinja",
          mistrallarge5::mistrallarge5_chat_format(),
          { "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]" }, {},
          kNemo, "", "", "", kNemo + kNemo },
        { "spark25", "", spark25_bf16::spark_chat_format(), {}, kArgs, kKeyed, "", "", "", kKeyed + kKeyed },
        { "flint", "../../../deploy/chat-templates/flint-chat-template.jinja", flint_format(), {}, kArgs, kKeyed, "", "", "", kKeyed + kKeyed },
        { "hyv3", "hyv3", hyv3_format(), {},
          { "<think>", "</think>", "<tool_calls>", "</tool_calls>", "<tool_call>", "</tool_call>",
            "<tool_sep>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>" },
          kHy3, "", "", "", twice(kHy3, "<tool_call>", "</tool_call>\n") },
        { "hyv4flash", "", hyv4flash::hy4_chat_format(), {},
          { "<think:opensource>", "</think:opensource>", "<tool_calls:opensource>",
            "</tool_calls:opensource>", "<tool_call:opensource>", "</tool_call:opensource>",
            "<arg_key:opensource>", "</arg_key:opensource>", "<arg_value:opensource>",
            "</arg_value:opensource>" },
          kHy4, "", "", "", twice(kHy4, "<tool_call:opensource>", "</tool_call:opensource>") },
        { "ernie55", "../../../deploy/chat-templates/ernie55-chat-template.jinja", ernie55::ernie55_chat_format(), {},
          { "<ernie:think>", "</ernie:think>", "<ernie:tool_call>", "</ernie:tool_call>" },
          kErnie, "", "", "", twice(kErnie, "<invoke", "</invoke>") },
        { "deepseek41", "", rad::arch::deepseek41_chat_format(), {},
          { "<think>", "</think>", D },
          kDs, "", "", "", twice(kDs, "<" + D + " invoke", "</" + D + " invoke>\n") },
        { "inkling2", "", inkling2::inkling2_chat_format(),
          { "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>",
            "<|content_invoke_tool_json|>" }, {},
          kInk, "<|message_model|><|content_text|>", "<|end_message|>", "", kInk + kInk },
        { "gptoss", "", gptoss_format(),
          { "<|start|>", "<|end|>", "<|channel|>", "<|message|>", "<|constrain|>", "<|call|>" }, {},
          "<|start|>assistant" + kOss, "<|channel|>final<|message|>", "<|end|>", "", "", kOss },
        { "museglimmer", "", museglimmer::muse_chat_format(),
          { "<|eom|>", "<|start|>", "<|message|>", "<|eot|>" }, {},
          kNext + kMuse, "to=commentary<|message|>", "", "", kMuse + kNext + kMuse, kMuse },
    };
    return f;
}

/* The vocabulary: the family's markers, and every other character as a token of its own. */
std::shared_ptr<Vocab> vocab_of(const Family& m) {
    VocabBuild vb;
    vb.tokens = { "<eos-of-test>" };
    vb.types  = { RAD_TT_CONTROL };
    vb.eos    = 0;
    for (const std::string& t : m.control) { vb.tokens.push_back(t); vb.types.push_back(RAD_TT_CONTROL); }
    for (const std::string& t : m.plain) { vb.tokens.push_back(t); vb.types.push_back(RAD_TT_USER_DEFINED); }
    for (int c = 32; c < 127; ++c) { vb.tokens.push_back(std::string(1, (char)c)); vb.types.push_back(RAD_TT_NORMAL); }
    for (const char* t : { "\n", "\xEF\xBD\x9C" }) { vb.tokens.push_back(t); vb.types.push_back(RAD_TT_NORMAL); }
    vb.chat_template = m.fixture.empty()
        ? std::string("{% for t in tools %}{{ t.function.name }}{% endfor %}"
                      "{% for m in messages %}{{ m.content }}{% for c in m.tool_calls %}"
                      "{{ c.function.name }}{% endfor %}{% endfor %}")
        : rad_chattest::read_text_file(std::string(RAD_CHAT_FIXTURES) + "/" + m.fixture +
                                       (m.fixture.ends_with(".jinja") ? "" : "/chat_template.jinja"));
    auto v = std::make_shared<Vocab>();
    return v->load(std::move(vb)) >= 0 ? v : nullptr;
}

const json& tools() {
    static const json t = json::parse(R"([{"type":"function","function":{"name":"read",
      "description":"Read a file.","parameters":{"type":"object","properties":{
      "path":{"type":"string"}},"required":["path"]}}}])");
    return t;
}

std::vector<int32_t> join(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

struct Read {
    server::ParsedMessage msg;
    bool refused = false;      /* the grammar refused a token */
    bool armed = false;        /* and whether it constrains by the end */
    bool complete = false;
    bool reasons = false;      /* the format has a reasoning block */
};

/* One model as the server runs it. */
struct Served {
    const Family& m;
    std::shared_ptr<Vocab> v;
    TokenView view;
    server::ChatTemplateBridge br;
    bool ok = false;
    std::string reasoning_format;      /* the request's, or "" for the default */

    explicit Served(const Family& f) : m(f), v(vocab_of(f)) {
        if (!v || view.init(v) < 0) return;
        ok = br.init(*v, m.declared, m.name) >= 0 && br.tool_refusal().empty();
        if (!ok) ::radtest::fail(__FILE__, __LINE__, m.name + ": " + br.tool_refusal());
    }
    /* As the model writes it: markers as their tokens. */
    std::vector<int32_t> meant(const std::string& s) const {
        std::vector<int32_t> out;
        view.tokenize_special(s, &out);
        return out;
    }
    /* As a reply shows it: by ordinary tokens alone. */
    std::vector<int32_t> shown(const std::string& s) const {
        std::vector<int32_t> out;
        for (const char* p = s.c_str(); *p;) {
            const size_t n = (unsigned char)*p < 0x80 ? 1 : 3;
            out.push_back(v->find(std::string(p, n)));
            p += n;
        }
        return out;
    }
    /* `think`: the reply reasons first, with `thought` in its block. */
    Read read(const std::vector<int32_t>& reply, const std::string& choice,
              const std::vector<int32_t>* thought = nullptr, bool closed = true) const {
        Read r;
        server::ChatRenderOptions opt;
        opt.enable_thinking = thought != nullptr;
        opt.tool_choice = choice;
        if (!reasoning_format.empty()) opt.reasoning_format = reasoning_format;
        server::ChatRender out;
        std::string why;
        const json msgs = json::array({ { { "role", "user" }, { "content", "hi" } } });
        if (br.apply(msgs, tools(), opt, &out, &why) < 0) {
            ::radtest::fail(__FILE__, __LINE__, m.name + ": " + why);
            return r;
        }
        std::unique_ptr<GbnfGrammar> g;
        if (!out.grammar.empty()) {
            std::vector<std::string> words;
            std::vector<int32_t> ids;
            for (const auto& t : out.grammar_triggers) {
                const std::vector<int32_t> one = meant(t.value);
                if (one.size() == 1) ids.push_back(one[0]);
                else words.push_back(t.value);
            }
            if (GbnfGrammar::create(out.grammar, "root", &view, out.grammar_lazy, words, ids, &g, &why) < 0) {
                ::radtest::fail(__FILE__, __LINE__, m.name + ": " + why);
                return r;
            }
            if (!out.grammar_lazy && !out.generation_prompt.empty() &&
                g->accept_str(out.generation_prompt) < 0)
                ::radtest::fail(__FILE__, __LINE__, m.name + ": the prompt's prefix was refused");
        }
        Detokenizer d(v, {}, false, out.preserved_tokens);
        std::unique_ptr<server::IReplyReader> rd = out.parser->open();
        const auto give = [&](const std::string& text) {
            rd->control_text(d.control_text());
            rd->feed(text, nullptr);
        };
        std::vector<int32_t> head = meant(m.start);
        if (thought) {
            if (m.name == "gptoss") {       /* the Harmony reader tells no markers */
                out.think_open = "<|channel|>analysis<|message|>";
                out.think_close = "<|end|><|start|>assistant";
                out.think_starts_open = false;
            }
            if (m.name == "museglimmer")    /* its close names the answer's channel, as m.open does */
                out.think_close = "<|eom|><|start|>assistant ";
            head = join({ meant(out.think_starts_open ? "" : out.think_frame + out.think_open), *thought,
                          meant(closed ? out.think_close : "") });
            r.reasons = !out.think_close.empty() &&
                        (out.think_starts_open || out.generation_prompt.find(out.think_close) == std::string::npos);
        }
        const std::vector<int32_t> all = join({ head, reply });
        for (size_t i = 0; i < all.size(); ++i) {
            /* The sampler keeps a lazy grammar from a block that holds its calls back. */
            const bool gated = thought && out.grammar_after_reasoning && i < head.size();
            if (g && !gated && !r.refused && g->accept_token(all[i]) < 0) r.refused = true;
            give(d.push(all[i]));
        }
        give(d.flush());
        rd->finish(nullptr);
        r.msg = rd->message();
        r.armed = g && out.grammar_lazy && !g->awaiting_trigger();
        r.complete = g && !r.refused && g->complete();
        return r;
    }
};

void check_call(const Family& m, const Read& r, const char* what) {
    if (r.msg.tool_calls.size() != 1 || r.msg.tool_calls[0].name != "read" ||
        json::parse(r.msg.tool_calls[0].arguments) != json::parse("{\"path\":\"a.txt\"}"))
        ::radtest::fail(__FILE__, __LINE__, m.name + ", " + what + ": " +
                        std::to_string(r.msg.tool_calls.size()) + " calls, content \"" +
                        r.msg.content + "\"");
    if (r.refused) ::radtest::fail(__FILE__, __LINE__, m.name + ", " + what + ": the grammar refused it");
}

/* How a reply shows a call: in a fence, in backticks, in a sentence, and the opener alone. */
std::vector<std::string> shows(const Family& m) {
    return { "```\n" + m.call + "\n```", "It is `" + m.call + "`.",
             "I would write " + m.call + " here.",
             "It opens with " + m.call.substr(0, m.call.find("read")) + " and a name." };
}

}  // namespace

TEST(every_format_reads_the_call_its_model_writes) {
    for (const Family& m : families()) {
        const Served s(m);
        CHECK(s.ok);
        if (!s.ok) continue;
        const auto msg = [&](const std::string& t) {
            return join({ s.meant(m.open), s.shown(t), s.meant(m.close) });
        };
        check_call(m, s.read(s.meant(m.first.empty() ? m.call : m.first), "auto"), "a call");
        const Read r = s.read(join({ msg("Reading it."), s.meant(m.call) }), "auto");
        check_call(m, r, "text, then a call");
        if (r.msg.content != "Reading it.")
            ::radtest::fail(__FILE__, __LINE__, m.name + ": content \"" + r.msg.content + "\", reasoning \"" +
                            r.msg.reasoning + "\"");
        if (m.two.empty()) continue;
        const Read two = s.read(s.meant(m.two), "auto");
        if (two.msg.tool_calls.size() != 2 || two.refused || !two.msg.content.empty())
            ::radtest::fail(__FILE__, __LINE__, m.name + ": two calls read as " +
                            std::to_string(two.msg.tool_calls.size()) + (two.refused ? ", refused" : "") +
                            ", content \"" + two.msg.content + "\"");
    }
}

TEST(every_format_keeps_a_call_shown_while_thinking_in_the_reasoning) {
    for (const Family& m : families()) {
        const Served s(m);
        CHECK(s.ok);
        if (!s.ok) continue;
        for (const std::string& t : shows(m)) {
            const std::vector<int32_t> thought = s.shown(t);
            const std::vector<int32_t> msg = join({ s.meant(m.open), s.shown("Done."), s.meant(m.close) });
            const Read r = s.read(msg, "auto", &thought);
            if (!r.reasons) break;
            if (!r.msg.tool_calls.empty() || r.msg.content != "Done." || r.msg.reasoning != t || r.armed || r.refused)
                ::radtest::fail(__FILE__, __LINE__, m.name + ": " + std::to_string(r.msg.tool_calls.size()) +
                                " calls" + (r.armed ? ", grammar armed" : "") + (r.refused ? ", refused" : "") +
                                ", content \"" + r.msg.content + "\", reasoning \"" + r.msg.reasoning + "\" for \"" + t + "\"");
            check_call(m, s.read(s.meant(m.first.empty() ? m.call : m.first), "auto", &thought),
                       "a call after it was shown in the reasoning");
            const Read cut = s.read({}, "auto", &thought, /*closed=*/false);
            if (!cut.msg.tool_calls.empty() || cut.msg.reasoning != t)
                ::radtest::fail(__FILE__, __LINE__, m.name + ": " + std::to_string(cut.msg.tool_calls.size()) +
                                " calls in a block that never closed, reasoning \"" + cut.msg.reasoning + "\"");
        }
    }
}

TEST(every_format_keeps_a_shown_call_as_text) {
    for (const Family& m : families()) {
        const Served s(m);
        CHECK(s.ok);
        if (!s.ok) continue;
        for (const std::string& t : shows(m)) {
            const std::vector<int32_t> msg = join({ s.meant(m.open), s.shown(t), s.meant(m.close) });
            const Read r = s.read(msg, "auto");
            if (!r.msg.tool_calls.empty() || r.msg.content != t || r.armed || r.refused)
                ::radtest::fail(__FILE__, __LINE__, m.name + ": " + std::to_string(r.msg.tool_calls.size()) +
                                " calls" + (r.armed ? ", grammar armed" : "") +
                                (r.refused ? ", refused" : "") + ", content \"" + r.msg.content +
                                "\" for \"" + t + "\"");
            check_call(m, s.read(join({ msg, s.meant(m.call) }), "auto"), "a shown call, then one");
        }
    }
}

/* reasoning_format "none": the reply's framing is left in the answer, and the rule is the same. */
TEST(every_format_keeps_a_shown_call_as_text_without_a_reasoning_split) {
    for (const Family& m : families()) {
        Served s(m);
        CHECK(s.ok);
        if (!s.ok) continue;
        s.reasoning_format = "none";
        for (const std::string& t : shows(m)) {
            const std::vector<int32_t> msg = join({ s.meant(m.open), s.shown(t), s.meant(m.close) });
            const Read r = s.read(msg, "auto");
            if (!r.msg.tool_calls.empty() || r.msg.content.find(t) == std::string::npos || r.armed || r.refused)
                ::radtest::fail(__FILE__, __LINE__, m.name + ": " + std::to_string(r.msg.tool_calls.size()) +
                                " calls" + (r.refused ? ", refused" : "") + ", content \"" + r.msg.content +
                                "\" for \"" + t + "\"");
            check_call(m, s.read(join({ msg, s.meant(m.call) }), "auto"), "a shown call, then one");
        }
    }
}

TEST(every_format_writes_a_forced_call_with_its_token) {
    for (const Family& m : families()) {
        const Served s(m);
        CHECK(s.ok);
        if (!s.ok) continue;
        const std::string& call = m.first.empty() ? m.call : m.first;
        const Read a = s.read(s.meant(call), "required");
        check_call(m, a, "a forced call");
        if (!a.complete) ::radtest::fail(__FILE__, __LINE__, m.name + ": the forced call is not complete");
        if (!s.read(s.shown(call), "required").refused)
            ::radtest::fail(__FILE__, __LINE__, m.name + ": a forced call may be spelled out");
    }
}

/* Muse Glimmer's header alone, in an answer: each of its tokens spelled is text, a real one is
 * framing and never shown, and a header that begins with its token is one. */
TEST(muse_reads_a_message_header_by_its_tokens) {
    for (const Family& m : families()) {
        if (m.name != "museglimmer") continue;
        const Served s(m);
        REQUIRE(s.ok);
        const std::vector<int32_t> open = s.meant("to=user<|message|>");
        for (const char* t : { "A reply ends with <|eom|><|start|>assistant to=user<|message|> or not.",
                               "<|start|>assistant to=self<|message|>", "a < b, and <|eom|>" }) {
            const Read r = s.read(join({ open, s.shown(t) }), "auto");
            CHECK_EQ(r.msg.content, std::string(t));
            CHECK(r.msg.reasoning.empty());
            CHECK(!r.refused);
            CHECK(r.complete);
        }
        const Read end = s.read(join({ open, s.shown("Done."), s.meant("<|eom|>") }), "auto");
        CHECK_EQ(end.msg.content, std::string("Done."));
        CHECK(end.complete);
        /* The model may leave <|eom|> out. */
        const Read cut = s.read(join({ open, s.shown("Look."), s.meant("<|start|>assistant " + m.first) }), "auto");
        CHECK_EQ(cut.msg.content, std::string("Look."));
        CHECK_EQ(cut.msg.tool_calls.size(), (size_t)1);
    }
}
