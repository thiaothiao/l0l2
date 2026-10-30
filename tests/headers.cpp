#include <l0l2/core.hpp>
#include <l0l2/version.hpp>

double otherTranslationUnit();
int main()
{
    return otherTranslationUnit() == 1.0 && !l0l2::metadata::libVersion.empty()
               ? 0
               : 1;
}
