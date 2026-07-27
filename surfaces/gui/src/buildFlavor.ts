// This fork does not yet publish updater artifacts signed with its own key.
// Keep self-update off so an upstream release cannot overwrite the fork and a
// fork release cannot fail verification against somebody else's public key.
export const SELF_UPDATE_ENABLED = false;
export const FORK_REPOSITORY = "KenLin666Bot/openworker";
