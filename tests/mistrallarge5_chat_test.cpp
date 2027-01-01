/* NemoChonk-Nano (Mistral Tekken v15): [THINK] reasoning, [TOOL_CALLS]NAME[ARGS]{json} calls,
 * streaming, the lazy call grammar, and deploy/chat-templates/mistrallarge5.jinja.
 *
 * The expected renders match a restatement of mistral_common's v15 rules, printed for the same
 * conversations by `tools/mistrallarge5_chat_check.py --print` (mistral_common itself is not run;
 * the script checks the template against the restatement with jinja2). Here the same template runs through Radiance's own
 * Jinja engine and chat layer. */
#include "rad_test.h"
#include "chatparse_test_util.h"
#include "server/oai.h"
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "../arch/mistrallarge5/chat.h"

#include "util/json.h"
#include <string>

using namespace rad;
using json = Json;

static const json& tools() {
    static const json t = json::parse(R"([
      {"type":"function","function":{"name":"get_weather","description":"Weather for a city.",
        "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},
                      "required":["city"]}}},
      {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}
    ])");
    return t;
}

static ChatFormat format() { return rad_chattest::format_from_abi(mistrallarge5::mistrallarge5_chat_format()); }

/* The template ends the prompt at [/INST] or [/TOOL_RESULTS]: the generation prompt is empty. */
static std::shared_ptr<const ReplyParser> parser(bool with_tools = true) {
    return rad_chattest::make_parser(format(), "", with_tools ? &tools() : nullptr, true, { "</s>" });
}

TEST(mistrallarge5_format_is_valid_and_names_its_markers) {
    const ChatFormat f = format();
    CHECK(f.has_reasoning());
    CHECK(f.has_tools());
    CHECK(f.object_args());
    CHECK(f.reasoning_in_prompt == ChatThink::Never);
    /* The decoder must render these special tokens for the parser to see them. */
    const std::vector<std::string> m = chat_format_markers(f);
    for (const char* want : { "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]" })
        CHECK(std::find(m.begin(), m.end(), std::string(want)) != m.end());
}

TEST(mistrallarge5_reasoning_then_answer) {
    auto p = parser(false);
    REQUIRE(p != nullptr);
    const std::string s = "[THINK]The user greets me.\nReply briefly.[/THINK]Hello! How can I help?";
    const ReplyMessage m = reply_parse(*p, s);
    CHECK_EQ(m.reasoning, std::string("The user greets me.\nReply briefly."));
    CHECK_EQ(m.content, std::string("Hello! How can I help?"));
    CHECK(m.calls.empty());
    rad_chattest::check_one_byte_stream(*p, s, m);
    /* No block (low effort may skip it): all content. */
    const ReplyMessage n = reply_parse(*p, "Just the answer.");
    CHECK(n.reasoning.empty());
    CHECK_EQ(n.content, std::string("Just the answer."));
    /* An empty block, the other way low effort could go. */
    const ReplyMessage e = reply_parse(*p, "[THINK][/THINK]Short.");
    CHECK(e.reasoning.empty());
    CHECK_EQ(e.content, std::string("Short."));
}

TEST(mistrallarge5_parallel_calls_after_reasoning_survive_one_byte_streaming) {
    auto p = parser();
    REQUIRE(p != nullptr);
    const std::string s =
        "[THINK]Two lookups.[/THINK]"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}"
        "[TOOL_CALLS]ping[ARGS]{}";
    bool strict = false;
    const ReplyMessage m = reply_parse(*p, s, &strict);
    CHECK(strict);
    CHECK_EQ(m.reasoning, std::string("Two lookups."));
    CHECK(m.content.empty());
    REQUIRE_EQ(m.calls.size(), (size_t)2);
    CHECK_EQ(m.calls[0].name, std::string("get_weather"));
    const json a = json::parse(m.calls[0].arguments);
    CHECK_EQ(a["city"].get<std::string>(), std::string("Paris"));
    CHECK_EQ(a["days"].get<int>(), 3);
    CHECK_EQ(m.calls[1].name, std::string("ping"));
    CHECK(json::parse(m.calls[1].arguments) == json::object());
    CHECK(m.calls[0].closed);
    CHECK(m.calls[1].closed);
    rad_chattest::check_one_byte_stream(*p, s, m);
}

TEST(mistrallarge5_content_before_a_call_and_unclosed_reasoning) {
    auto p = parser();
    REQUIRE(p != nullptr);
    const ReplyMessage a = reply_parse(*p, "Let me check.[TOOL_CALLS]ping[ARGS]{}");
    CHECK_EQ(a.content, std::string("Let me check."));
    REQUIRE_EQ(a.calls.size(), (size_t)1);
    CHECK_EQ(a.calls[0].name, std::string("ping"));
    /* [TOOL_CALLS] inside an unclosed block ends it (MistralParser, parser:241-245). */
    const ReplyMessage b =
        reply_parse(*p, "[THINK]I need the weather.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"}");
    CHECK_EQ(b.reasoning, std::string("I need the weather."));
    REQUIRE_EQ(b.calls.size(), (size_t)1);
    CHECK_EQ(json::parse(b.calls[0].arguments)["city"].get<std::string>(), std::string("Oslo"));
    /* Without tools in the request, call syntax is content. */
    auto np = parser(false);
    REQUIRE(np != nullptr);
    const ReplyMessage c = reply_parse(*np, "Text [TOOL_CALLS]ping[ARGS]{}");
    CHECK(c.calls.empty());
}

/* A model asked to show a call writes its native syntax inside a ``` fence. That is content, and no
 * call; a call after the closed fence is still one. */
TEST(mistrallarge5_quoted_call_inside_a_code_fence_stays_content) {
    auto p = parser();
    REQUIRE(p != nullptr);
    const std::string call = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"}";
    const std::string fenced = "A call looks like this:\n```\n" + call + "\n```\nIt asks for the weather.";
    const ReplyMessage a = reply_parse(*p, fenced);
    CHECK(a.calls.empty());
    CHECK_EQ(a.content, fenced);
    rad_chattest::check_one_byte_stream(*p, fenced, a);
    /* The same after a reasoning block, with a language name on the fence and two quoted calls. */
    const std::string two = "```text\n" + call + call + "\n```";
    const ReplyMessage b = reply_parse(*p, "[THINK]Only show it.[/THINK]" + two);
    CHECK(b.calls.empty());
    CHECK_EQ(b.reasoning, std::string("Only show it."));
    CHECK_EQ(b.content, two);
    rad_chattest::check_one_byte_stream(*p, "[THINK]Only show it.[/THINK]" + two, b);
    /* A real call after the closed fence. */
    const std::string then_real = fenced + "\n[TOOL_CALLS]ping[ARGS]{}";
    const ReplyMessage c = reply_parse(*p, then_real);
    REQUIRE_EQ(c.calls.size(), (size_t)1);
    CHECK_EQ(c.calls[0].name, std::string("ping"));
    CHECK_EQ(c.content, fenced);
    rad_chattest::check_one_byte_stream(*p, then_real, c);
    /* Fences in the reasoning do not count: the call after them is real. */
    const std::string thought = "[THINK]Try ```\nls[/THINK][TOOL_CALLS]ping[ARGS]{}";
    const ReplyMessage d = reply_parse(*p, thought);
    REQUIRE_EQ(d.calls.size(), (size_t)1);
    rad_chattest::check_one_byte_stream(*p, thought, d);
}

/* The server tells where a control token's text starts. `#` stands for a [TOOL_CALLS] the model wrote
 * as the control token; one spelled out in the reply is a quotation, wherever it stands. */
static ReplyMessage told(const ReplyParser& p, const std::string& marked, size_t chunk) {
    std::string s;
    std::vector<size_t> at;
    for (const char c : marked) {
        if (c == '#') { at.push_back(s.size()); s += "[TOOL_CALLS]"; }
        else s += c;
    }
    std::unique_ptr<ReplyStream> r = p.open();
    size_t next = 0;
    for (size_t i = 0; i < s.size(); i += chunk) {
        std::vector<size_t> here;
        for (; next < at.size() && at[next] < i + chunk; ++next) here.push_back(at[next] - i);
        r->control_text(here);
        r->feed(std::string_view(s).substr(i, chunk), nullptr);
    }
    r->finish(nullptr);
    return r->message();
}

static std::string rtrim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}

TEST(mistrallarge5_a_spelled_out_opener_is_a_quotation) {
    /* As the server reads a vocabulary that has the opener as one token. */
    std::shared_ptr<const ReplyParser> p;
    {
        ChatFormat f = format();
        f.token_markers = { { "[TOOL_CALLS]", 9, 0, 12 } };
        std::shared_ptr<const ReplyFormat> rf;
        std::string why;
        ReplyOptions ro;
        ro.tools = &tools();
        ro.terminators = { "</s>" };
        CHECK_OK(ReplyFormat::compile(f, &rf, &why));
        REQUIRE(rf != nullptr);
        CHECK_OK(ReplyParser::create(rf, ro, &p, &why));
    }
    REQUIRE(p != nullptr);
    const std::string quoted = "[TOOL_CALLS]ping[ARGS]{}";
    for (const size_t chunk : { (size_t)1, (size_t)7, (size_t)4096 }) {
        /* In backticks, in plain text and in a block, each with a real call after it. */
        const std::vector<std::string> texts = { "A call is `" + quoted + "`, on one line.",
                                                 "It starts with `[TOOL_CALLS]function_name[ARGS]`.",
                                                 "I would write " + quoted + " here.",
                                                 "```\n" + quoted + "\n```\n" };
        for (const std::string& text : texts) {
            const ReplyMessage a = told(*p, text, chunk);
            CHECK(a.calls.empty());
            CHECK_EQ(a.content, rtrim(text));
            const ReplyMessage b = told(*p, text + "#get_weather[ARGS]{\"city\": \"Oslo\"}", chunk);
            REQUIRE_EQ(b.calls.size(), (size_t)1);
            CHECK_EQ(b.calls[0].name, std::string("get_weather"));
            CHECK_EQ(b.content, rtrim(text));
        }
        /* A real call in a block that was never closed. */
        const ReplyMessage c = told(*p, "```\nls\n#ping[ARGS]{}", chunk);
        REQUIRE_EQ(c.calls.size(), (size_t)1);
        CHECK_EQ(c.content, std::string("```\nls"));
        /* Quoted in the reasoning, which goes on; the real one ends an open block as before. */
        const ReplyMessage d = told(*p, "[THINK]They want " + quoted + " shown.[/THINK]Done.", chunk);
        CHECK(d.calls.empty());
        CHECK_EQ(d.reasoning, "They want " + quoted + " shown.");
        CHECK_EQ(d.content, std::string("Done."));
        const ReplyMessage e = told(*p, "[THINK]Not " + quoted + " but#ping[ARGS]{}", chunk);
        REQUIRE_EQ(e.calls.size(), (size_t)1);
        CHECK_EQ(e.reasoning, "Not " + quoted + " but");
        /* Parallel calls, and the marker inside an argument. */
        const ReplyMessage f =
            told(*p, "#get_weather[ARGS]{\"city\": \"[TOOL_CALLS]\"}#ping[ARGS]{}", chunk);
        REQUIRE_EQ(f.calls.size(), (size_t)2);
        CHECK_EQ(json::parse(f.calls[0].arguments)["city"].get<std::string>(),
                 std::string("[TOOL_CALLS]"));
        CHECK_EQ(f.calls[1].name, std::string("ping"));
    }
}

TEST(mistrallarge5_grammar_starts_on_tool_calls) {
    const ChatFormat f = format();
    ChatGrammarRequest req;
    req.tools = &tools();
    ChatGrammar g;
    std::string why;
    CHECK_OK(chat_format_grammar(f, req, &g, &why));
    CHECK(g.lazy);
    CHECK(!g.text.empty());
    REQUIRE_EQ(g.trigger_words.size(), (size_t)1);
    CHECK_EQ(g.trigger_words[0], std::string("[TOOL_CALLS]"));
}

/* Where the vocabulary has the opener as one token, the grammar takes that token and not its
 * characters, so a forced call cannot be spelled out. */
TEST(mistrallarge5_grammar_takes_the_opener_as_its_token) {
    ChatFormat f = format();
    f.token_markers = { { "[TOOL_CALLS]", 9, 0, 12 } };
    for (const bool forced : { false, true }) {
        ChatGrammarRequest req;
        req.tools = &tools();
        req.require_call = forced;
        ChatGrammar g;
        std::string why;
        CHECK_OK(chat_format_grammar(f, req, &g, &why));
        CHECK(g.text.find("<[9]> \"ping\"") != std::string::npos);
        CHECK(g.text.find("\"[TOOL_CALLS]") == std::string::npos);
    }
}

static ChatTemplate& tmpl() {
    static ChatTemplate t;
    static bool loaded = false;
    if (!loaded) {
        const std::string path =
            std::string(RAD_CHAT_FIXTURES) + "/../../../deploy/chat-templates/mistrallarge5.jinja";
        const std::string src = rad_chattest::read_text_file(path);
        CHECK(!src.empty());
        CHECK_EQ(t.load(src, "<s>", "</s>"), RAD_OK);
        loaded = true;
    }
    return t;
}

static std::string render(const json& messages, const json& tools, const ChatOptions& opt,
                          int* rc = nullptr) {
    ChatPrompt p;
    const int r = tmpl().apply(messages, tools, opt, &p);
    if (rc) *rc = r;
    else CHECK_EQ(r, RAD_OK);
    return p.prompt;
}

TEST(mistrallarge5_template_renders_settings_and_effort_levels) {
    REQUIRE(tmpl().ready());
    CHECK(tmpl().caps().tools);
    CHECK(tmpl().caps().tool_calls);
    CHECK(tmpl().caps().system_role);
    const json hello = json::parse(R"([{"role":"user","content":"Hello"}])");
    CHECK_EQ(render(hello, json::array(), ChatOptions{}),
             std::string("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
                         "[INST]Hello[/INST]"));
    for (const char* level : { "low", "high", "max" }) {
        ChatOptions o;
        o.template_kwargs["reasoning_effort"] = json(level).dump();
        CHECK(render(hello, json::array(), o).find(std::string("{\"reasoning_effort\": \"") + level +
                                                   "\"}") != std::string::npos);
    }
    for (const char* bad : { "none", "medium", "xhigh" }) {
        ChatOptions o;
        o.quiet = true;
        o.template_kwargs["reasoning_effort"] = json(bad).dump();
        int rc = 0;
        render(hello, json::array(), o, &rc);
        CHECK(rc < 0);
    }
    ChatOptions off;
    off.enable_thinking = false;
    CHECK(render(hello, json::array(), off).find("{\"reasoning_effort\": \"low\"}") != std::string::npos);

    const json sys = json::parse(R"([{"role":"system","content":"Be terse."},{"role":"user","content":"Hi"},
                                     {"role":"user","content":"there"}])");
    ChatOptions low;
    low.template_kwargs["reasoning_effort"] = "\"low\"";
    CHECK_EQ(render(sys, json::array(), low),
             std::string("<s>[SYSTEM_PROMPT]Be terse.[/SYSTEM_PROMPT]"
                         "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"
                         "[INST]Hi\n\nthere[/INST]"));
}

TEST(mistrallarge5_template_matches_mistral_common_for_tools_history) {
    const json history = json::parse(R"([
      {"role":"system","content":"Use tools."},
      {"role":"user","content":"Weather in Paris and ping?"},
      {"role":"assistant","content":"","reasoning_content":"Two calls.","tool_calls":[
        {"id":"abc123def","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":3}"}},
        {"id":"zzz999yyy","type":"function","function":{"name":"ping","arguments":"{}"}}]},
      {"role":"tool","tool_call_id":"zzz999yyy","content":"pong"},
      {"role":"tool","tool_call_id":"abc123def","content":"{\"temp\": 21}"},
      {"role":"assistant","content":"21 °C and pong.","reasoning_content":"Report."},
      {"role":"user","content":"Thanks"}
    ])");
    ChatOptions o;
    o.template_kwargs["reasoning_effort"] = "\"high\"";
    const std::string got = render(history, tools(), o);
    const std::string want =
        "<s>[SYSTEM_PROMPT]Use tools.[/SYSTEM_PROMPT]"
        "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
        "\"description\": \"Weather for a city.\", \"parameters\": {\"type\": \"object\", "
        "\"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, "
        "\"required\": [\"city\"]}}}, {\"type\": \"function\", \"function\": {\"name\": \"ping\", "
        "\"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}]"
        "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]Weather in Paris and ping?[/INST][THINK]Two calls.[/THINK]"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}[TOOL_CALLS]ping[ARGS]{}</s>"
        "[TOOL_RESULTS]{\"temp\": 21}[/TOOL_RESULTS][TOOL_RESULTS]pong[/TOOL_RESULTS]"
        "[THINK]Report.[/THINK]21 °C and pong.</s>[INST]Thanks[/INST]";
    CHECK_EQ(got, want);
}

TEST(mistrallarge5_template_output_reads_back_through_the_parser) {
    /* What the template writes for an assistant turn is what the parser reads as that turn. */
    const json history = json::parse(R"([
      {"role":"user","content":"Ping?"},
      {"role":"assistant","content":"Sure.","reasoning_content":"Call it.","tool_calls":[
        {"id":"c1","type":"function","function":{"name":"ping","arguments":"{}"}}]}
    ])");
    ChatOptions o;
    o.add_generation_prompt = false;
    const std::string prompt = render(history, tools(), o);
    const std::string head = "[INST]Ping?[/INST]";
    const size_t at = prompt.find(head);
    REQUIRE(at != std::string::npos);
    std::string turn = prompt.substr(at + head.size());
    REQUIRE(turn.size() > 4 && turn.ends_with("</s>"));
    turn.resize(turn.size() - 4);
    auto p = parser();
    REQUIRE(p != nullptr);
    const ReplyMessage m = reply_parse(*p, turn);
    CHECK_EQ(m.reasoning, std::string("Call it."));
    CHECK_EQ(m.content, std::string("Sure."));
    REQUIRE_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, std::string("ping"));
}

/* ------------------------------------------------------------- why the plugin declares it
 *
 * The template names [TOOL_CALLS] and [THINK], so llama.cpp's hand-written Mistral handler claims
 * it and the template analysis declines to describe it. Without the plugin's declaration
 * (RAD_ARCH_CHAT_FORMAT in mistrallarge5.cpp) the server would serve replies as unsplit content
 * and refuse every request with tools. */
TEST(mistrallarge5_template_analysis_declines_so_the_plugin_declares_the_format) {
    const std::string src = rad_chattest::read_text_file(
        std::string(RAD_CHAT_FIXTURES) + "/../../../deploy/chat-templates/mistrallarge5.jinja");
    REQUIRE(!src.empty());
    ChatFormat g;
    std::string refused, why;
    CHECK(chat_format_from_template(src, "<s>", "</s>", &g, &refused, &why) < 0);
    CHECK(!why.empty());
    /* The declaration itself compiles into a runnable reply format. */
    std::shared_ptr<const ReplyFormat> rf;
    CHECK_OK(ReplyFormat::compile(format(), &rf, &why));
    CHECK(rf != nullptr);
}

/* ------------------------------------------------------------- streaming, token by token
 *
 * What the decoder hands the parser: each special token arrives whole (its id renders as the
 * marker text), ordinary text arrives in BPE pieces. The deltas are what the OpenAI stream sends
 * as reasoning_content, content and tool_calls[i].function.{name,arguments}. */
struct Collected {
    std::string reasoning, content;
    std::vector<std::string> names, args;
    std::vector<int> ended;
    std::vector<std::string> order;   /* event kinds, for ordering checks */
};

static Collected stream_tokens(const ReplyParser& p, const std::vector<std::string>& toks,
                               size_t* reasoning_seen_at = nullptr) {
    Collected c;
    auto st = p.open();
    std::vector<ReplyEvent> ev;
    auto take = [&] {
        for (const ReplyEvent& e : ev) {
            /* No delta may carry a marker's spelling: the client would show it. */
            for (const char* m : { "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>" })
                CHECK(e.text.find(m) == std::string::npos);
            switch (e.kind) {
            case ReplyEvent::Reasoning: c.reasoning += e.text; c.order.push_back("R"); break;
            case ReplyEvent::Content:   c.content += e.text;   c.order.push_back("C"); break;
            case ReplyEvent::CallBegin:
                REQUIRE_EQ((size_t)e.call, c.names.size());
                c.names.push_back(e.text);
                c.args.emplace_back();
                c.order.push_back("B" + std::to_string(e.call));
                break;
            case ReplyEvent::CallArgs:
                REQUIRE(e.call < c.args.size());
                c.args[e.call] += e.text;
                c.order.push_back("A" + std::to_string(e.call));
                break;
            case ReplyEvent::CallEnd:
                c.ended.push_back((int)e.call);
                c.order.push_back("E" + std::to_string(e.call));
                break;
            }
        }
        ev.clear();
    };
    for (size_t i = 0; i < toks.size(); ++i) {
        st->feed(toks[i], &ev);
        take();
        if (reasoning_seen_at && *reasoning_seen_at == 0 && !c.reasoning.empty())
            *reasoning_seen_at = i + 1;
    }
    st->finish(&ev);
    take();
    return c;
}

TEST(mistrallarge5_token_stream_gives_reasoning_then_two_call_deltas) {
    auto p = parser();
    REQUIRE(p != nullptr);
    const std::vector<std::string> toks = {
        "[THINK]", "The", " user", " wants", " Paris", " weather", " and", " a", " ping", ".",
        "[/THINK]",
        "[TOOL_CALLS]", "get", "_weather", "[ARGS]", "{\"", "city", "\":", " \"", "Par", "is",
        "\",", " \"", "days", "\":", " ", "2", "}",
        "[TOOL_CALLS]", "ping", "[ARGS]", "{}", "</s>" };
    size_t first_reasoning = 0;
    const Collected c = stream_tokens(*p, toks, &first_reasoning);
    CHECK_EQ(c.reasoning, std::string("The user wants Paris weather and a ping."));
    /* Reasoning streams as it is written, not when the block closes. */
    CHECK(first_reasoning > 0 && first_reasoning < 10);
    CHECK(c.content.empty());
    REQUIRE_EQ(c.names.size(), (size_t)2);
    CHECK_EQ(c.names[0], std::string("get_weather"));
    CHECK_EQ(c.names[1], std::string("ping"));
    const json a0 = json::parse(c.args[0]);
    CHECK_EQ(a0["city"].get<std::string>(), std::string("Paris"));
    CHECK_EQ(a0["days"].get<int>(), 2);
    CHECK(json::parse(c.args[1]) == json::object());
    REQUIRE_EQ(c.ended.size(), (size_t)2);
    /* Call 0 closes before call 1 opens: its object's brace ends it. */
    auto at = [&](const std::string& k) {
        return (size_t)(std::find(c.order.begin(), c.order.end(), k) - c.order.begin());
    };
    CHECK(at("E0") < at("B1"));
    CHECK(at("R") < at("B0"));
    /* The streamed pieces add up to the buffered parse. */
    std::string whole;
    for (const std::string& t : toks) whole += t;
    const ReplyMessage m = reply_parse(*p, whole);
    CHECK_EQ(m.reasoning, c.reasoning);
    REQUIRE_EQ(m.calls.size(), (size_t)2);
    CHECK(json::parse(m.calls[0].arguments) == a0);
}

TEST(mistrallarge5_token_stream_answer_drops_the_end_token) {
    auto p = parser();
    REQUIRE(p != nullptr);
    const Collected c = stream_tokens(
        *p, { "[THINK]", "Greet", ".", "[/THINK]", "Hello", "!", " How", " can", " I", " help", "?",
              "</s>" });
    CHECK_EQ(c.reasoning, std::string("Greet."));
    CHECK_EQ(c.content, std::string("Hello! How can I help?"));
    CHECK(c.names.empty());
    /* A marker split across two feeds (a decoder flushing mid-spelling) still parses. */
    const Collected d = stream_tokens(
        *p, { "[THI", "NK]", "Hm", "[/TH", "INK]", "Ok", "[TOOL_", "CALLS]", "pi", "ng", "[AR", "GS]",
              "{", "}" });
    CHECK_EQ(d.reasoning, std::string("Hm"));
    CHECK_EQ(d.content, std::string("Ok"));
    REQUIRE_EQ(d.names.size(), (size_t)1);
    CHECK_EQ(d.names[0], std::string("ping"));
    CHECK_EQ(d.ended.size(), (size_t)1);
}

TEST(mistrallarge5_call_syntax_quoted_inside_arguments_stays_an_argument) {
    auto p = parser();
    REQUIRE(p != nullptr);
    const std::string s =
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"a [TOOL_CALLS]ping[ARGS]{} b\"}";
    const ReplyMessage m = reply_parse(*p, s);
    REQUIRE_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(json::parse(m.calls[0].arguments)["city"].get<std::string>(),
             std::string("a [TOOL_CALLS]ping[ARGS]{} b"));
    rad_chattest::check_one_byte_stream(*p, s, m);
}

TEST(mistrallarge5_whitespace_before_a_call_is_not_content) {
    /* vLLM's MistralParser drops whitespace-only content before tools
     * (drop_whitespace_only_content_before_tools); so does this parser. */
    auto p = parser();
    REQUIRE(p != nullptr);
    const ReplyMessage m = reply_parse(*p, "[THINK]x[/THINK]\n\n[TOOL_CALLS]ping[ARGS]{}");
    CHECK_EQ(m.reasoning, std::string("x"));
    CHECK(m.content.empty());
    REQUIRE_EQ(m.calls.size(), (size_t)1);
    /* An unfinished call is reported open, so the server does not run it. */
    const ReplyMessage o = reply_parse(*p, "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pa");
    REQUIRE_EQ(o.calls.size(), (size_t)1);
    CHECK(!o.calls[0].closed);
}

TEST(mistrallarge5_tool_choice_required_and_named_constrain_the_whole_reply) {
    const ChatFormat f = format();
    ChatGrammarRequest req;
    req.tools = &tools();
    req.require_call = true;
    ChatGrammar g;
    std::string why;
    CHECK_OK(chat_format_grammar(f, req, &g, &why));
    CHECK(!g.lazy);
    CHECK(g.text.find("get_weather") != std::string::npos);
    req.only_tool = "ping";
    ChatGrammar n;
    CHECK_OK(chat_format_grammar(f, req, &n, &why));
    CHECK(!n.lazy);
    CHECK(n.text.find("ping") != std::string::npos);
    CHECK(n.text.find("get_weather") == std::string::npos);
}

/* ------------------------------------------------------------- the effort ladder, as probed
 *
 * Server::probe_reasoning_efforts renders low, medium, high, xhigh and max and keeps the ones the
 * template takes; the level whose render equals a render naming none is the default. Restated on
 * the template directly, plus the off-word probe the server runs at startup. */
struct ProbedTemplate final : server::IChatTemplate {
    const ChatTemplate* t;
    explicit ProbedTemplate(const ChatTemplate* t_) : t(t_) {}
    int apply(const json& messages, const json& tools, const server::ChatRenderOptions& opt,
              server::ChatRender* out, std::string* why) const override {
        ChatOptions o;
        o.enable_thinking = opt.enable_thinking;
        o.template_kwargs = opt.template_kwargs;
        o.quiet = opt.quiet;
        ChatPrompt p;
        const int st = t->apply(messages, tools, o, &p);
        if (st < 0) {
            if (why) *why = p.error;
            return st;
        }
        out->prompt = p.prompt;
        return RAD_OK;
    }
    bool supports_tools() const override { return true; }
    bool supports_reasoning() const override { return true; }
};

TEST(mistrallarge5_effort_ladder_is_low_high_max_with_high_the_default) {
    const json hello = json::parse(R"([{"role":"user","content":"Hello"}])");
    ChatOptions q;
    q.quiet = true;
    int rc = 0;
    const std::string plain = render(hello, json::array(), q, &rc);
    REQUIRE_EQ(rc, RAD_OK);
    std::vector<std::string> set, same;
    for (const char* w : { "low", "medium", "high", "xhigh", "max" }) {
        ChatOptions o;
        o.quiet = true;
        o.template_kwargs["reasoning_effort"] = json(w).dump();
        const std::string r = render(hello, json::array(), o, &rc);
        if (rc < 0) continue;
        set.push_back(w);
        if (r == plain) same.push_back(w);
    }
    REQUIRE_EQ(set.size(), (size_t)3);
    CHECK_EQ(set[0], std::string("low"));
    CHECK_EQ(set[1], std::string("high"));
    CHECK_EQ(set[2], std::string("max"));
    REQUIRE_EQ(same.size(), (size_t)1);
    CHECK_EQ(same[0], std::string("high"));

    /* "none" and "minimal" are not levels of this template; the server reads them as
     * enable_thinking = false, which the template renders as "low". */
    const ProbedTemplate pt(&tmpl());
    CHECK(server::probe_off_efforts(pt).empty());
    const server::OffSwitch sw = server::probe_off_switch(pt);
    CHECK(sw.read);
    CHECK_EQ(sw.level, std::string("low"));
    CHECK_EQ(server::off_efforts_note({}, sw),
             std::string("'none' and 'minimal' do not turn thinking off: this template renders "
                         "enable_thinking false as 'low'"));
    server::ChatRenderOptions opt;
    server::apply_off_effort({}, sw, "none", /*replace=*/true, &opt);
    CHECK(!opt.enable_thinking);
    server::ChatRender r;
    std::string why;
    CHECK_OK(pt.apply(hello, json::array(), opt, &r, &why));
    CHECK(r.prompt.find("{\"reasoning_effort\": \"low\"}") != std::string::npos);
}

TEST(mistrallarge5_multi_turn_object_arguments_developer_role_and_unmatched_results) {
    /* Arguments as an object (some clients send them parsed), a developer message (a system
     * message), results whose ids match no call (kept in arrival order), and a second user turn
     * after a tool round, with the first turn's reasoning kept in history. */
    const json history = json::parse(R"([
      {"role":"developer","content":"Be brief."},
      {"role":"user","content":"Ping twice."},
      {"role":"assistant","reasoning_content":"Two pings.","tool_calls":[
        {"id":"a","type":"function","function":{"name":"ping","arguments":{}}},
        {"id":"b","type":"function","function":{"name":"ping","arguments":""}}]},
      {"role":"tool","tool_call_id":"x","content":"pong 1"},
      {"role":"tool","content":"pong 2"},
      {"role":"assistant","content":"Done."},
      {"role":"user","content":"Weather in Rome?"}
    ])");
    ChatOptions o;
    o.template_kwargs["reasoning_effort"] = "\"max\"";
    const std::string got = render(history, tools(), o);
    const size_t tools_at = got.find("[AVAILABLE_TOOLS]");
    REQUIRE(tools_at != std::string::npos);
    CHECK(got.starts_with("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
    /* Tools and settings once, before the first user turn only. */
    CHECK(got.find("[AVAILABLE_TOOLS]", tools_at + 1) == std::string::npos);
    CHECK(got.find("[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Ping twice.[/INST]") !=
          std::string::npos);
    CHECK(got.ends_with("[INST]Ping twice.[/INST][THINK]Two pings.[/THINK]"
                        "[TOOL_CALLS]ping[ARGS]{}[TOOL_CALLS]ping[ARGS]{}</s>"
                        "[TOOL_RESULTS]pong 1[/TOOL_RESULTS][TOOL_RESULTS]pong 2[/TOOL_RESULTS]"
                        "Done.</s>[INST]Weather in Rome?[/INST]"));
}

RAD_TEST_MAIN()
