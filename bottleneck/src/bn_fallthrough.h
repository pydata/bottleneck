#ifndef BN_FALLTHROUGH_H_
#define BN_FALLTHROUGH_H_

/* Mark intentional switch fallthroughs so builds can enable
 * -Wimplicit-fallthrough. The attribute is a statement in C, so it
 * needs its own semicolon at the use site: BN_FALLTHROUGH;
 * Compilers without it (MSVC, older GCC) get an empty statement. */
#if defined(__has_attribute)
    #if __has_attribute(fallthrough)
        #define BN_FALLTHROUGH __attribute__((fallthrough))
    #endif
#endif
#ifndef BN_FALLTHROUGH
    #if defined(__GNUC__) && __GNUC__ >= 7
        #define BN_FALLTHROUGH __attribute__((fallthrough))
    #else
        #define BN_FALLTHROUGH
    #endif
#endif

#endif /* BN_FALLTHROUGH_H_ */
