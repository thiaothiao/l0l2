#include <l0l2/leastsquares/cardinality/checkpoint.hpp>
#include <l0l2/leastsquares/cardinality/execution.hpp>

bool cardinalityOtherTranslationUnit()
{
    return l0l2::linearmodel::leastsquares::cardinalityExact(0.5) ==
           l0l2::linearmodel::leastsquares::CardinalityRational("1/2");
}
