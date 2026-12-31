/* The AQL backend's handler for the runtime's system events, called with events made up here: what
 * it reports, and whether the process ends. It needs no card and no driver, so nothing below
 * starts the backend. */
#include "rad_test.h"
#include "../core/device/aql.cpp"

#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP

#include <sys/wait.h>

namespace {
uint64_t g_read = 0, g_write = 0;
}
/* A queue of the test is a plain struct, which the runtime's own readers would not know. */
extern "C" uint64_t hsa_queue_load_read_index_scacquire(const hsa_queue_t*) { return g_read; }
extern "C" uint64_t hsa_queue_load_write_index_scacquire(const hsa_queue_t*) { return g_write; }

namespace {

struct Out { int exit_code = -1; int status = -1; std::string text; };

/* The handler runs in a child. `exit_code` is the child's when the handler ended the process, and
 * -1 when it returned `status`. `kernargs`: the running packet's argument block. */
Out deliver(const hsa_amd_event_t& ev, void* kernargs = nullptr) {
    Out o;
    int p[2];
    if (pipe(p) != 0) return o;
    const pid_t child = fork();
    if (child == 0) {
        dup2(p[1], 2);
        close(p[0]);
        using namespace rad;
        G().dev.resize(2);
        G().dev[0].agent.handle = 100;
        G().dev[1].agent.handle = 101;
        static hsa_kernel_dispatch_packet_t ring[4] = {};
        ring[1].header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
        ring[1].kernel_object = 7;
        ring[1].kernarg_address = kernargs;
        static hsa_queue_t q = {};
        q.base_address = ring;
        static Stream s;
        s.ord = 1;
        s.q = &q;
        s.mask = 3;
        G().streams.push_back(&s);
        g_names[7] = "the_hung_kernel";
        g_read = 1;
        g_write = 2;
        dprintf(2, "returned %d\n", (int)on_system_event(&ev, nullptr));
        _exit(0);
    }
    close(p[1]);
    char buf[4096];
    for (ssize_t n; (n = read(p[0], buf, sizeof buf)) > 0;) o.text.append(buf, (size_t)n);
    close(p[0]);
    int st = 0;
    if (child < 0 || waitpid(child, &st, 0) != child) return o;
    const size_t at = o.text.find("returned ");
    if (at != std::string::npos) o.status = atoi(o.text.c_str() + at + 9);
    else o.exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    return o;
}

hsa_amd_event_t reset_of(uint64_t agent, hsa_amd_hw_exception_reset_cause_t cause) {
    hsa_amd_event_t e = {};
    e.event_type = HSA_AMD_GPU_HW_EXCEPTION_EVENT;
    e.hw_exception.agent.handle = agent;
    e.hw_exception.reset_cause = cause;
    return e;
}

bool has(const Out& o, const char* s) { return o.text.find(s) != std::string::npos; }

/* Memory that cannot be read, as VRAM may be while its card is reset. */
void* unreadable() { return mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); }

}  // namespace

TEST(a_card_reset_names_the_kernel_and_exits_70) {
    const Out o = deliver(reset_of(101, HSA_AMD_HW_EXCEPTION_CAUSE_GPU_HANG), unreadable());
    CHECK_EQ(o.exit_code, 70);
    CHECK(has(o, "device 1: the driver reports a reset after a GPU hang"));
    CHECK(has(o, "the_hung_kernel"));
}

TEST(an_ecc_reset_says_so) {
    const Out o = deliver(reset_of(100, HSA_AMD_HW_EXCEPTION_CAUSE_ECC), unreadable());
    CHECK_EQ(o.exit_code, 70);
    CHECK(has(o, "device 0: the driver reports a reset after an ECC error"));
    CHECK(!has(o, "the_hung_kernel"));   /* it is on the other card */
}

TEST(the_reset_of_a_card_not_in_use_does_not_end_the_process) {
    const Out o = deliver(reset_of(555, HSA_AMD_HW_EXCEPTION_CAUSE_GPU_HANG));
    CHECK_EQ(o.status, (int)HSA_STATUS_SUCCESS);
    CHECK(has(o, "a card this process does not use"));
}

/* The driver sends an ECC reset as a memory fault as well. */
TEST(an_ecc_memory_fault_on_a_card_not_in_use_does_not_end_the_process) {
    hsa_amd_event_t e = {};
    e.event_type = HSA_AMD_GPU_MEMORY_FAULT_EVENT;
    e.memory_fault.agent.handle = 555;
    e.memory_fault.fault_reason_mask = HSA_AMD_MEMORY_FAULT_SRAMECC;
    const Out o = deliver(e);
    CHECK_EQ(o.status, (int)HSA_STATUS_SUCCESS);
    CHECK(has(o, "sram-ecc"));
    CHECK(has(o, "a card this process does not use"));
}

TEST(a_memory_fault_that_is_an_ecc_error_leaves_the_arguments_alone) {
    hsa_amd_event_t e = {};
    e.event_type = HSA_AMD_GPU_MEMORY_FAULT_EVENT;
    e.memory_fault.agent.handle = 101;
    e.memory_fault.fault_reason_mask = HSA_AMD_MEMORY_FAULT_SRAMECC;
    const Out o = deliver(e, unreadable());
    CHECK_EQ(o.exit_code, 70);
    CHECK(has(o, "sram-ecc"));
    CHECK(has(o, "the_hung_kernel"));
}

TEST(a_memory_fault_still_locates_the_arguments) {
    static uint64_t args[rad::kKargMax / 8] = { 0x12345678 };
    hsa_amd_event_t e = {};
    e.event_type = HSA_AMD_GPU_MEMORY_FAULT_EVENT;
    e.memory_fault.agent.handle = 101;
    e.memory_fault.fault_reason_mask = HSA_AMD_MEMORY_FAULT_PAGE_NOT_PRESENT;
    const Out o = deliver(e, args);
    CHECK_EQ(o.exit_code, 70);
    CHECK(has(o, "page-not-present"));
    CHECK(has(o, "argument +0 = 0x12345678"));
}

TEST(an_unknown_event_is_named_and_left_to_the_runtime) {
    hsa_amd_event_t e = {};
    e.event_type = (hsa_amd_event_type_t)99;
    const Out o = deliver(e);
    CHECK_EQ(o.status, (int)HSA_STATUS_ERROR);
    CHECK(has(o, "system event type 99"));
}

TEST(the_runtime_shutting_down_is_no_error) {
    hsa_amd_event_t e = {};
    e.event_type = HSA_AMD_SYSTEM_SHUTDOWN_EVENT;
    const Out o = deliver(e);
    CHECK_EQ(o.status, (int)HSA_STATUS_SUCCESS);
    CHECK(!has(o, "system event type"));
}

#else
TEST(needs_a_build_with_hip) { SKIP("built without HIP"); }
#endif

RAD_TEST_MAIN()
