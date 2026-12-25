// Copyright 2010-2019 Keith Goodman
// Copyright 2019 Bottleneck Developers
#include "bottleneck.h"
#include "iterators.h"

/* typedefs and prototypes ----------------------------------------------- */

/* function pointer for functions passed to nonreducer */
typedef PyObject *(*nr_t)(PyArrayObject *, double, double);

static PyObject *
nonreducer(char *name,
           PyObject *args,
           PyObject *kwds,
           nr_t,
           nr_t,
           nr_t,
           nr_t,
           int inplace);

/* replace --------------------------------------------------------------- */

/* dtype = [['float64'], ['float32']] */
static BN_OPT_3 PyObject *
replace_DTYPE0(PyArrayObject *a, double old, double new) {
    iter it;
    init_iter_all(&it, a, 0, 1);
    BN_BEGIN_ALLOW_THREADS
    const npy_DTYPE0 oldf = (npy_DTYPE0)old;
    const npy_DTYPE0 newf = (npy_DTYPE0)new;
    const npy_intp stride = it.stride;
    if (old == old) {
        WHILE {
            npy_DTYPE0* array = PA(DTYPE0);
            FOR {
                array[it.i * stride] = array[it.i * stride] == oldf ? newf : array[it.i * stride];
            }
            NEXT
        }
    } else {
        WHILE {
            npy_DTYPE0* array = PA(DTYPE0);
            FOR {
                array[it.i * stride] = array[it.i * stride] != array[it.i * stride] ? newf : array[it.i * stride];
            }
            NEXT
        }
    }
    BN_END_ALLOW_THREADS
    Py_INCREF((PyObject*)a);
    return (PyObject *)a;
}
/* dtype end */


/* dtype = [['int64'], ['int32']] */
static BN_OPT_3 PyObject *
replace_DTYPE0_values(PyArrayObject *a, npy_DTYPE0 oldint, npy_DTYPE0 newint) {
    iter it;
    init_iter_all(&it, a, 0, 1);
    BN_BEGIN_ALLOW_THREADS
    const npy_intp stride = it.stride;
    WHILE {
        npy_DTYPE0* array = (npy_DTYPE0 *)it.pa;
        npy_intp i;
        // clang has a large perf regression when using the FOR macro here
        for (i=0; i < it.length; i++) {
            array[i * stride] = array[i * stride] == oldint ? newint : array[i * stride];
        }
        NEXT
    }
    BN_END_ALLOW_THREADS
    Py_INCREF((PyObject*)a);
    return (PyObject *)a;
}

static PyObject *
replace_DTYPE0(PyArrayObject *a, double old, double new) {
    if (old == old) {
        const npy_DTYPE0 oldint = (npy_DTYPE0)old;
        const npy_DTYPE0 newint = (npy_DTYPE0)new;
        if (oldint != old) {
            VALUE_ERR("Cannot safely cast `old` to int");
            return NULL;
        }
        if (newint != new) {
            VALUE_ERR("Cannot safely cast `new` to int");
            return NULL;
        }
        return replace_DTYPE0_values(a, oldint, newint);
    }
    Py_INCREF((PyObject*)a);
    return (PyObject *)a;
}
/* dtype end */

static int
replace_exact_int64(PyObject *obj, double approximation, npy_int64 *value, const char *arg) {
    if (PyIndex_Check(obj)) {
        PyObject *index = PyNumber_Index(obj);
        if (index == NULL) return 0;
        int overflow;
        long long exact = PyLong_AsLongLongAndOverflow(index, &overflow);
        Py_DECREF(index);
        if (PyErr_Occurred()) return 0;
        if (!overflow) {
            *value = (npy_int64)exact;
            return 1;
        }
    } else if (approximation >= -9223372036854775808.0 &&
               approximation < 9223372036854775808.0) {
        *value = (npy_int64)approximation;
        if ((double)*value == approximation) return 1;
    }

    PyErr_Format(PyExc_ValueError, "Cannot safely cast `%s` to int", arg);
    return 0;
}


static PyObject *
replace(PyObject *self, PyObject *args, PyObject *kwds) {
    return nonreducer("replace",
                      args,
                      kwds,
                      replace_float64,
                      replace_float32,
                      replace_int64,
                      replace_int32,
                      1);
}


/* python strings -------------------------------------------------------- */

PyObject *pystr_a = NULL;
PyObject *pystr_old = NULL;
PyObject *pystr_new = NULL;

static int
intern_strings(void) {
    pystr_a = PyUnicode_InternFromString("a");
    pystr_old = PyUnicode_InternFromString("old");
    pystr_new = PyUnicode_InternFromString("new");
    return pystr_a && pystr_old && pystr_new;
}

/* nonreduce ------------------------------------------------------------- */

static inline int
parse_args(PyObject *args,
           PyObject *kwds,
           PyObject **a,
           PyObject **old,
           PyObject **new) {
    const Py_ssize_t nargs = PyTuple_GET_SIZE(args);
    const Py_ssize_t nkwds = kwds == NULL ? 0 : PyDict_Size(kwds);
    if (nkwds) {
        int nkwds_found = 0;
        switch (nargs) {
            case 2: *old = PyTuple_GET_ITEM(args, 1);
            case 1: *a = PyTuple_GET_ITEM(args, 0);
            case 0: break;
            default:
                TYPE_ERR("wrong number of arguments 1");
                return 0;
        }
        switch (nargs) {
            case 0:
                *a = PyDict_GetItem(kwds, pystr_a);
                if (*a == NULL) {
                    TYPE_ERR("Cannot find `a` keyword input");
                    return 0;
                }
                nkwds_found += 1;
            case 1:
                *old = PyDict_GetItem(kwds, pystr_old);
                if (*old == NULL) {
                    TYPE_ERR("Cannot find `old` keyword input");
                    return 0;
                }
                nkwds_found += 1;
            case 2:
                *new = PyDict_GetItem(kwds, pystr_new);
                if (*new == NULL) {
                    TYPE_ERR("Cannot find `new` keyword input");
                    return 0;
                }
                nkwds_found += 1;
                break;
            default:
                TYPE_ERR("wrong number of arguments 2");
                return 0;
        }
        if (nkwds_found != nkwds) {
            TYPE_ERR("wrong number of keyword arguments 3");
            return 0;
        }
        if (nargs + nkwds_found > 3) {
            TYPE_ERR("too many arguments");
            return 0;
        }
    } else {
        switch (nargs) {
            case 3:
                *a = PyTuple_GET_ITEM(args, 0);
                *old = PyTuple_GET_ITEM(args, 1);
                *new = PyTuple_GET_ITEM(args, 2);
                break;
            default:
                TYPE_ERR("wrong number of arguments 4");
                return 0;
        }
    }

    return 1;

}

static PyObject *
nonreducer(char *name,
           PyObject *args,
           PyObject *kwds,
           nr_t nr_float64,
           nr_t nr_float32,
           nr_t nr_int64,
           nr_t nr_int32,
           int inplace) {
    int dtype;
    double old, new;

    PyArrayObject *a;
    PyObject *y;

    PyObject *a_obj = NULL;
    PyObject *old_obj = NULL;
    PyObject *new_obj = NULL;

    if (!parse_args(args, kwds, &a_obj, &old_obj, &new_obj)) return NULL;

    /* convert to array if necessary */
    if (PyArray_Check(a_obj)) {
        a = (PyArrayObject *)a_obj;
        Py_INCREF((PyObject*)a);
    } else {
        if (inplace) {
            TYPE_ERR("works in place so input must be an array, "
                     "not (e.g.) a list");
            return NULL;
        }
        a = (PyArrayObject *)PyArray_FROM_O(a_obj);
        if (a == NULL) {
            return NULL;
        }
    }

    /* check for byte swapped input array */
    if (PyArray_ISBYTESWAPPED(a)) {
        Py_DECREF((PyObject *)a);
        return slow(name, args, kwds);
    }

    /* old */
    if (old_obj == NULL) {
        RUNTIME_ERR("`old_obj` should never be NULL; please report this bug.");
        goto error;
    } else {
        old = PyFloat_AsDouble(old_obj);
        if (error_converting(old)) {
            TYPE_ERR("`old` must be a number");
            goto error;
        }
    }

    /* new */
    if (new_obj == NULL) {
        RUNTIME_ERR("`new_obj` should never be NULL; please report this bug.");
        goto error;
    } else {
        new = PyFloat_AsDouble(new_obj);
        if (error_converting(new)) {
            TYPE_ERR("`new` must be a number");
            goto error;
        }
    }

    dtype = PyArray_TYPE(a);

    /* At the 2**53 precision boundary, a double no longer uniquely
     * represents the integer argument. Preserve the original scalar. */
    const double exact_limit = 9007199254740992.0;
    if (dtype == NPY_int64 && old == old &&
        (((old >= exact_limit || old <= -exact_limit) && PyIndex_Check(old_obj)) ||
         ((new >= exact_limit || new <= -exact_limit) && PyIndex_Check(new_obj)))) {
        npy_int64 old64, new64;
        if (!replace_exact_int64(old_obj, old, &old64, "old") ||
            !replace_exact_int64(new_obj, new, &new64, "new")) goto error;
        y = replace_int64_values(a, old64, new64);
    }
    else if (dtype == NPY_float64) y = nr_float64(a, old, new);
    else if (dtype == NPY_float32) y = nr_float32(a, old, new);
    else if (dtype == NPY_int64)   y = nr_int64(a, old, new);
    else if (dtype == NPY_int32)   y = nr_int32(a, old, new);
    else                           y = slow(name, args, kwds);

    Py_DECREF((PyObject *)a);

    return y;

error:
    Py_DECREF((PyObject *)a);
    return NULL;

}

/* docstrings ------------------------------------------------------------- */

static char nonreduce_doc[] =
"Bottleneck nonreducing functions.";

static char replace_doc[] =
/* MULTILINE STRING BEGIN
replace(a, old, new)

Replace (inplace) given scalar values of an array with new values.

The equivalent numpy function:

    a[a==old] = new

Or in the case where old=np.nan:

    a[np.isnan(old)] = new

Parameters
----------
a : numpy.ndarray
    The input array, which is also the output array since this functions
    works inplace.
old : scalar
    All elements in `a` with this value will be replaced by `new`.
new : scalar
    All elements in `a` with a value of `old` will be replaced by `new`.

Returns
-------
Returns a view of the input array after performing the replacements,
if any.

Examples
--------
Replace zero with 3 (note that the input array is modified):

>>> a = np.array([1, 2, 0])
>>> bn.replace(a, 0, 3)
>>> a
array([1, 2, 3])

Replace np.nan with 0:

>>> a = np.array([1, 2, np.nan])
>>> bn.replace(a, np.nan, 0)
>>> a
array([ 1.,  2.,  0.])

MULTILINE STRING END */

/* python wrapper -------------------------------------------------------- */

static PyMethodDef
nonreduce_methods[] = {
    {"replace", (PyCFunction)replace, VARKEY, replace_doc},
    {NULL, NULL, 0, NULL}
};


static struct PyModuleDef
nonreduce_def = {
   PyModuleDef_HEAD_INIT,
   "nonreduce",
   nonreduce_doc,
   -1,
   nonreduce_methods
};


PyMODINIT_FUNC
PyInit_nonreduce(void)
{
    PyObject *m = PyModule_Create(&nonreduce_def);
    if (m == NULL) return NULL;

    #ifdef Py_GIL_DISABLED
        PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
    #endif

    import_array();
    if (!intern_strings()) {
        return NULL;
    }
    return m;
}
