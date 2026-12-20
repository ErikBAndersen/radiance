/* cpu_isa_child.h -- run one case of the current test binary in a child process with
 * RADIANCE_CPU_ISA set (or unset), and return what it printed. The cap is read once per process, so
 * a test that wants to see it applied needs a fresh process. Linux only, like the tests' hosts. */
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace cpu_isa_child {

/* `suite` and `test` name the case (rad_test.h's `--suite` and a name pattern); the child sees
 * RAD_TEST_CPU_ISA_CHILD=1. Returns the child's stdout and stderr, and its exit status in *rc. */
inline std::string run(const char* suite, const char* test, const char* cap, int* rc) {
    int fd[2];
    if (pipe(fd) != 0) { *rc = -1; return std::string(); }
    const pid_t pid = fork();
    if (pid < 0) { *rc = -1; return std::string(); }
    if (pid == 0) {
        dup2(fd[1], 1);
        dup2(fd[1], 2);
        close(fd[0]);
        close(fd[1]);
        setenv("RAD_TEST_CPU_ISA_CHILD", "1", 1);
        if (cap) setenv("RADIANCE_CPU_ISA", cap, 1);
        else unsetenv("RADIANCE_CPU_ISA");
        execl("/proc/self/exe", "/proc/self/exe", "--suite", suite, test, (char*)nullptr);
        _exit(127);
    }
    close(fd[1]);
    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = read(fd[0], buf, sizeof buf)) > 0) out.append(buf, (size_t)n);
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    *rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    return out;
}

/* The integer after `key` (for example "simd=") in the child's output, or -1. */
inline int value_of(const std::string& out, const char* key) {
    const size_t at = out.find(key);
    if (at == std::string::npos) return -1;
    return atoi(out.c_str() + at + std::string(key).size());
}

}  // namespace cpu_isa_child
