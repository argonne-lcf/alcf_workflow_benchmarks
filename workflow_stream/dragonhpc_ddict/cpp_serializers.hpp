/**
 * @class SerializableDoubleVector
 * @brief A Serializable Vector of Doubles (updated for Dragon 0.15)
 *
 * Backwards-compatible wrapper: inherits from dragon::SerializableBase,
 * implements type_id(), val() and keeps getVal() for legacy code.
 * Note: producer.cpp now uses the built-in dragon::SerializableDoubleVector
 * directly, so this header is only kept for reference / legacy builds.
 */

#include <dragon/serializable.hpp>
#include <dragon/serializable_types.h>

namespace custom {

class SerializableDoubleVector : public dragon::SerializableBase {
    public:
    SerializableDoubleVector(std::vector<double> vec);
    SerializableDoubleVector(size_t size);
    virtual void serialize(dragonFLISendHandleDescr_t* sendh, uint64_t arg, const bool buffer, const timespec_t* timeout) const override;
    static SerializableDoubleVector deserialize(dragonFLIRecvHandleDescr_t* recvh, uint64_t* arg, const timespec_t* timeout);
    const std::vector<double>& getVal() const;
    std::vector<double> val() const;
    virtual int type_id() const override;
    private:
    std::vector<double> mVal;
};

class SerializableDouble2DVector : public dragon::SerializableBase {
    public:
    SerializableDouble2DVector(std::vector<std::vector<double>> vec);
    virtual void serialize(dragonFLISendHandleDescr_t* sendh, uint64_t arg, const bool buffer, const timespec_t* timeout) const override;
    static SerializableDouble2DVector deserialize(dragonFLIRecvHandleDescr_t* recvh, uint64_t* arg, const timespec_t* timeout);
    const std::vector<std::vector<double>>& getVal() const;
    std::vector<std::vector<double>> val() const;
    virtual int type_id() const override;
    private:
    std::vector<std::vector<double>> mVal;
};

}
