// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// Requests from a shader to the program that started it, which carries them out with its
// own rights (sex_satin::requests has the other half). Define REQUESTS_BINDING first, and
// enable GL_EXT_shader_explicit_arithmetic_types_int64 and GL_KHR_memory_scope_semantics.

#define REQUEST_LOG 1u
#define REQUEST_READ 2u
#define REQUEST_WAKE 3u

#define REQUEST_DONE 1u
#define REQUEST_REFUSED 2u
#define REQUEST_FAILED 3u

struct RequestSlot {
    uint sequence; // the ticket + 1 once the rest is written
    uint op;
    uint flags;
    uint reserved;
    uvec4 a;
    uvec2 b;
    uvec2 result; // address of a status word and what follows it, or 0
    uvec4 spare;
};

layout(std430, binding = REQUESTS_BINDING) buffer Requests {
    uint magic;
    uint version;
    uint slots; // a power of two
    uint pad0[13];
    uint head; // only shaders write it
    uint dropped;
    uint pad1[14];
    uint tail; // only the program writes it
    uint pad2[31];
    RequestSlot slot[];
} requests;

// Everything written before this is seen by the CPU, and the CPU's writes by what follows,
// while the dispatch still runs. Scope 0 is SPIR-V's CrossDevice.
void request_fence() {
    memoryBarrier(0, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
}

// Never waits. False when the ring was full: the request is dropped and counted.
bool request(uint op, uint flags, uvec4 a, uvec2 b, uint64_t result) {
    uint ticket = atomicAdd(requests.head, 1u);
    if (ticket - requests.tail >= requests.slots) {
        atomicAdd(requests.dropped, 1u);
        return false;
    }
    uint n = ticket & (requests.slots - 1u);
    requests.slot[n].op = op;
    requests.slot[n].flags = flags;
    requests.slot[n].a = a;
    requests.slot[n].b = b;
    requests.slot[n].result = unpack32(result);
    request_fence();
    requests.slot[n].sequence = ticket + 1u;
    return true;
}
